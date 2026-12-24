"""Strengths / partial matches / gaps, built from small checked steps.

    posting ──bullets (code) or parse subagent (JSON)──> requirements
    each requirement ──embed + search──> its own evidence (not the whole posting's)
    requirement + its evidence ──judge subagent (JSON)──>
        key terms, quote, what's missing, verdict
    code checks the verdict:
        * the quote must really be in the evidence, or it's a gap
        * a key term the candidate never mentions can't be a strength
        * "something is missing" can't be a strength
    partials + gaps ──advice subagent (JSON)──> one action each
    code writes the Markdown: each requirement lands in exactly one section

The old single prompt asked a 4B model to do all of this at once. It listed
requirements as both strengths and gaps and hedged its strengths ("not
explicitly mentioned... implies"); see eval/compare-qwen3-4b-instruct-tightened.md.
"""

import re
from dataclasses import dataclass, field

from . import llm, prompts, terms
from .chunking import Chunk
from .retrieval import VectorIndex

# Evidence chunks each requirement is judged against.
PER_REQUIREMENT_K = 3
# Extra chunks retrieved for each term when looking for it in other words.
TERM_K = 2

VERDICTS = ("strength", "partial", "gap")

_EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "bonus": {"type": "boolean"}},
                "required": ["text", "bonus"],
            },
        },
    },
    "required": ["requirements"],
}

_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        # Ollama writes these in alphabetical order, which is the order to think in.
        "asked_for": {"type": "array", "items": {"type": "string"}},
        "best_evidence_id": {"type": "string"},
        "copied_quote": {"type": "string"},
        "missing": {"type": "string"},
        "verdict": {"type": "string", "enum": list(VERDICTS)},
    },
    "required": ["asked_for", "best_evidence_id", "copied_quote", "missing", "verdict"],
}

_ADVICE_SCHEMA = {
    "type": "object",
    "properties": {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                # Alphabetical: the item number comes before the action written for it.
                "properties": {"item": {"type": "integer"}, "suggested_action": {"type": "string"}},
                "required": ["item", "suggested_action"],
            },
        }
    },
    "required": ["actions"],
}

# Alphabetical: copy the line first, then decide.
_REWORDED_SCHEMA = {
    "type": "object",
    "properties": {
        "copied_line": {"type": "string"},
        "shows_it": {"type": "string", "enum": ["yes", "no"]},
    },
    "required": ["copied_line", "shows_it"],
}

_HEDGES = re.compile(r"\b(impl(?:y|ies|ied)|suggests?|indicates?|likely|may have|not explicitly)\b", re.I)


@dataclass
class Requirement:
    text: str
    terms: list[str] = field(default_factory=list)
    bonus: bool = False


@dataclass
class Judgment:
    requirement: Requirement
    verdict: str                 # "strength" | "partial" | "gap"
    evidence_id: str = ""        # "E3", into the packet's numbered evidence list
    quote: str = ""
    missing: str = ""
    action: str = ""             # how to close it (partials and gaps)
    absent_terms: list[str] = field(default_factory=list)  # key words not in the candidate's files
    # (term, quote, evidence ID): absent words the candidate shows in other words.
    reworded: list[tuple[str, str, str]] = field(default_factory=list)


@dataclass
class Critique:
    judgments: list[Judgment]
    markdown: str = ""

    def by(self, verdict: str) -> list[Judgment]:
        return [j for j in self.judgments if j.verdict == verdict]

    @property
    def posting_terms(self) -> list[str]:
        """Every key term the judges found in the posting's requirements."""
        return [t for j in self.judgments for t in j.requirement.terms]


# --- Step 1: parse the posting ------------------------------------------------

_BULLET = re.compile(r"^\s*(?:[-*•●▪‣]|\d+[.)])\s+")
_BONUS = re.compile(r"\b(bonus|nice[- ]to[- ]have|preferred|a plus|optional)\b", re.I)
# Fewer bulleted lines than this and the posting is probably prose: ask the parser.
MIN_BULLETS = 3


def bulleted_requirements(posting: str) -> list[Requirement]:
    """Every bulleted line of the posting, read by code: exact and instant.

    A bullet is a bonus if it says so ("Bonus: ...", "... is a plus") or sits
    under a heading that does ("Nice to have").
    """
    found, under_bonus_heading = [], False
    for line in posting.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _BULLET.match(line):
            text = _BULLET.sub("", line).strip()
            found.append(Requirement(text, bonus=under_bonus_heading or bool(_BONUS.search(text))))
        elif len(stripped) < 60:  # a short non-bullet line is a heading
            under_bonus_heading = bool(_BONUS.search(stripped))
    return found


def _grounded_in(text: str, source_vocab: set[str], share: float = 0.6) -> bool:
    """True if most of `text`'s content words come from the source."""
    ws = terms.words(text)
    return bool(ws) and sum(terms.has_word(source_vocab, w) for w in ws) / len(ws) >= share


def extract_requirements(posting: str) -> list[Requirement]:
    """Bulleted postings are read by code. Prose postings go to the parse
    subagent, and anything it lists that the posting doesn't say is dropped."""
    bulleted = bulleted_requirements(posting)
    if len(bulleted) >= MIN_BULLETS:
        return bulleted
    posting_vocab = terms.vocabulary([posting])
    try:
        data = llm.chat_json(prompts.EXTRACT_REQUIREMENTS, f"JOB POSTING:\n{posting.strip()}",
                             _EXTRACT_SCHEMA)
    except llm.OutOfRoom:
        return bulleted
    requirements, seen = [], set()
    for item in data.get("requirements", []):
        text = " ".join(str(item.get("text", "")).split())
        if text and text.lower() not in seen and _grounded_in(text, posting_vocab):
            seen.add(text.lower())
            requirements.append(Requirement(text, bonus=bool(item.get("bonus")) or bool(_BONUS.search(text))))
    return requirements or bulleted


# --- Step 2: judge each requirement ---------------------------------------------

def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9%+#]+", " ", text.lower()).split())


def find_quote(quote: str, chunks: dict[str, Chunk], preferred: str = "", asked: str = "") -> str:
    """The evidence ID whose text really contains `quote`, or "" if none does.

    Accepts a quote with "..." in it if every piece is there, so a model that
    trims the middle of a bullet isn't punished. One word is too little to prove
    anything, unless `asked` (the requirement) names it: "Git" for "Experience with Git".
    """
    pieces = [_normalize(p) for p in re.split(r"\.\.\.|…", quote)]
    pieces = [p for p in pieces if p]
    if not pieces:
        return ""
    if sum(len(p.split()) for p in pieces) < 2 and not (
            terms.words(quote) and not terms.missing_words(quote, terms.vocabulary([asked]))):
        return ""
    order = ([preferred] if preferred in chunks else []) + [k for k in chunks if k != preferred]
    for eid in order:
        haystack = f" {_normalize(chunks[eid].text)} "
        if all(f" {p} " in haystack for p in pieces):  # whole words: "git" isn't in "github"
            return eid
    return ""


_LIST_START = re.compile(r".*\b(?:in|of|with|as|like|using|either|experience|know|knowledge)\s+", re.I)
_LIST_END = re.compile(r"\s+(?:and|with|for|in|to|on|at|is|are)\s+.*", re.I)


def alternatives(text: str) -> list[str]:
    """The choices in "one or more of C++, Python, or JavaScript"; [] if there are none."""
    text = re.sub(r"\b(?:one|any) or more of\b", "any of", text, flags=re.I)
    match = re.search(r"([^;:.()]+?),?\s+or\s+([^,;:.()]+)", text, re.I)
    if not match:
        return []
    first, *rest = match.group(1).split(",")
    items = [_LIST_START.sub("", first), *rest, _LIST_END.sub("", match.group(2))]
    return [i.strip() for i in items if terms.words(i)]


def meets_by_alternative(requirement: str, quote: str, missing: str, absent: list[str]) -> bool:
    """The quote shows one of the choices, and all that's missing is the other choices."""
    choices = alternatives(requirement)
    shown = terms.vocabulary([quote])
    if not any(not terms.missing_words(c, shown) for c in choices):
        return False
    others = terms.vocabulary(choices)
    lacking = [missing, *absent]
    return not re.search(r"\d", missing) and not any(terms.missing_words(m, others) for m in lacking)


def check_judgment(raw: dict, requirement: Requirement, chunks: dict[str, Chunk],
                   candidate_vocab: set[str]) -> Judgment:
    """Turn the judge's answer into a verdict code can stand behind."""
    verdict = raw.get("verdict") if raw.get("verdict") in VERDICTS else "gap"
    quote = " ".join(str(raw.get("copied_quote", "")).split()).strip(" \"'")
    missing = " ".join(str(raw.get("missing", "")).split())
    if missing.lower().strip(".") in {"", "none", "nothing", "n/a", "na"}:
        missing = ""

    # The judge names the requirement's key terms first. Keep the short ones the
    # requirement really says: a "term" that's the whole requirement is useless.
    # Capitalized names in the requirement ("Postgres", "AUC") always count.
    req_vocab = terms.vocabulary([requirement.text])
    requirement.terms = []
    for t in [*raw.get("asked_for", []), *capitalized_names(requirement.text)]:
        t = str(t).strip()
        if len(t.split()) <= 4 and terms.words(t) and _grounded_in(t, req_vocab, 1.0) \
                and t.lower() not in {x.lower() for x in requirement.terms}:
            requirement.terms.append(t)

    eid = find_quote(quote, chunks, str(raw.get("best_evidence_id", "")).strip("[] ").upper(),
                     requirement.text)
    if verdict != "gap" and not eid:
        # The model pointed at words that aren't in the evidence.
        return Judgment(requirement, "gap")
    if verdict == "gap":
        # The judge copied "A/B testing" for "experiment design" and still said
        # gap, depending only on chunk order. If its own verified quote shows
        # part of the requirement (terms.RELATED), that's a partial match.
        # Never a strength: code only raises a gap this far.
        quote_vocab = terms.vocabulary([quote])
        shown = terms.related_shown(requirement.text, quote_vocab) if eid else {}
        if not shown:
            return Judgment(requirement, "gap")
        verdict = "partial"
        missing = _drop_shown(missing, quote_vocab)

    # Key terms of the requirement that appear nowhere in the candidate's files.
    # One entry per missing word: "Postgres" and "Postgres warehouse" -> "Postgres".
    absent, seen = [], {}
    for t in sorted(requirement.terms, key=len):
        lacking = frozenset(terms.missing_words(t, candidate_vocab))
        if lacking and not any(lacking >= s for s in seen):
            seen[lacking] = t
            absent.append(t)
    absent.sort(key=requirement.terms.index)
    # "X or a similar Y" / "Docker, cloud, or Z": any one of them is enough.
    if meets_by_alternative(requirement.text, quote, missing, absent) and not _HEDGES.search(quote):
        return Judgment(requirement, "strength", eid, quote)
    if re.search(r"\bor\b", requirement.text, re.I) and len(absent) < len(requirement.terms):
        absent = []
    if verdict == "strength" and (absent or missing or _HEDGES.search(quote)):
        verdict = "partial"
    return Judgment(requirement, verdict, eid, quote, missing, absent_terms=absent)


def _drop_shown(missing: str, quote_vocab: set[str]) -> str:
    """Take out of the judge's "missing" list what its quote does show:
    "experiment design, precision, AUC" with quote "A/B testing" -> "precision, AUC"."""
    parts = [p.strip() for p in re.split(r",\s*|\s+and\s+", missing) if p.strip()]
    return ", ".join(p for p in parts if terms.missing_words(p, quote_vocab))


def capitalized_names(text: str) -> list[str]:
    """Capitalized words after the first: tool and product names like "Postgres"."""
    found = []
    for word in text.split()[1:]:
        word = word.strip(".,;:!?()\"'")
        if word[:1].isupper() and terms.words(word) and word not in found:
            found.append(word)
    return found


def _judge_message(requirement: Requirement, ids: list[str], chunks: dict[str, Chunk]) -> str:
    evidence = "\n\n".join(f"[{eid}] ({chunks[eid].section or 'General'})\n{chunks[eid].text}" for eid in ids)
    return f"REQUIREMENT:\n{requirement.text}\n\nEVIDENCE:\n{evidence}"


# --- Step 3: skills shown in other words ------------------------------------------
# The term check is word-level, and so is a 4B judge, mostly: "A/B testing" never
# matches "experiment design", "Airflow" never matches "data pipelines". The
# related-terms map (terms.RELATED) settles the pairs it knows, with no LLM call;
# a narrow subagent looks for the rest in other words, and code checks its quote.

def find_by_map(term: str, ids: list[str], chunks: dict[str, Chunk]) -> tuple[str, str]:
    """(evidence ID, quote) of a line that shows `term` through terms.RELATED, or
    ("", ""). Instant, so the subagent below only gets what the map can't settle.
    From a skills list, only the item: "A/B testing", not the whole line."""
    for eid in ids:
        for line in chunks[eid].text.splitlines():
            line = re.sub(r"^\s*[-*•]\s*", "", line).strip()
            items = re.split(r"[,;]\s*", line)
            for piece in (items if len(items) >= 4 else [line]):
                if piece and terms.related_shown(term, terms.vocabulary([piece])):
                    return eid, piece  # copied from the chunk, so it's really there
    return "", ""


def find_reworded(term: str, requirement: Requirement, ids: list[str],
                  chunks: dict[str, Chunk]) -> tuple[str, str]:
    """(evidence ID, quote) of a line that shows `term` in other words, or ("", "")."""
    eid, quote = find_by_map(term, ids, chunks)
    if eid:
        return eid, quote
    evidence = "\n\n".join(f"[{eid}] ({chunks[eid].section or 'General'})\n{chunks[eid].text}" for eid in ids)
    message = f"SKILL: {term}\n(from the job requirement: {requirement.text})\n\nEVIDENCE:\n{evidence}"
    try:
        data = llm.chat_json(prompts.REWORDED, message, _REWORDED_SCHEMA)
    except llm.OutOfRoom:
        return "", ""
    if data.get("shows_it") != "yes":
        return "", ""
    quote = " ".join(str(data.get("copied_line", "")).split()).strip(" \"'")
    eid = find_quote(quote, {k: chunks[k] for k in ids})
    return (eid, quote) if eid else ("", "")


def rescue_terms(j: Judgment) -> list[str]:
    """The terms of a judgment worth looking for in other words."""
    if j.verdict == "partial":
        return list(j.absent_terms)
    if j.verdict == "gap":
        return list(j.requirement.terms) or [j.requirement.text]
    return []


def rescue(j: Judgment, ids: list[str], chunks: dict[str, Chunk],
           term_ids: dict[str, list[str]] | None = None) -> None:
    """Move terms the candidate shows in other words out of "never mentioned",
    and turn a gap with any such evidence into a partial match.

    `term_ids` adds evidence retrieved for each term on its own: the chunks
    found for the whole requirement often miss a skills line.
    """
    todo = rescue_terms(j)
    if not todo:
        return
    unshown = []
    for term in todo:
        seen = ids + [i for i in (term_ids or {}).get(term, []) if i not in ids]
        eid, quote = find_reworded(term, j.requirement, seen, chunks)
        if eid:
            j.reworded.append((term, quote, eid))
        else:
            unshown.append(term)
    if j.verdict == "partial":
        j.absent_terms = unshown
    elif j.reworded:
        _term, j.quote, j.evidence_id = j.reworded.pop(0)
        j.verdict = "partial"
        j.missing = ", ".join(unshown)


# --- Step 4: actions -------------------------------------------------------------

def add_actions(judgments: list[Judgment], attempts: int = 2) -> None:
    """Advice subagent. Asks again for any item it skipped."""
    for _ in range(attempts):
        todo = [j for j in judgments if j.verdict != "strength" and not j.action]
        if not todo:
            return
        _advise(todo)


def _advise(todo: list[Judgment]) -> None:
    lines = []
    for n, j in enumerate(todo, start=1):
        note = _gap_note(j) if j.verdict == "partial" else "No related experience yet."
        lines.append(f"{n}. {j.requirement.text}\n   Note: {note}")
    try:
        data = llm.chat_json(prompts.ADVISE, "ITEMS:\n" + "\n".join(lines), _ADVICE_SCHEMA)
    except llm.OutOfRoom:
        return
    for entry in data.get("actions", []):
        n = entry.get("item")
        if isinstance(n, int) and 1 <= n <= len(todo) and not todo[n - 1].action:
            todo[n - 1].action = " ".join(str(entry.get("suggested_action", "")).split())


# --- Step 5: write it up ------------------------------------------------------------

def _label(j: Judgment) -> str:
    return f"**{j.requirement.text}**" + (" _(bonus)_" if j.requirement.bonus else "")


def _gap_note(j: Judgment) -> str:
    """What a partial match lacks: the judge's words, then code's term check."""
    parts = [j.missing.rstrip(".") + "."] if j.missing else []
    unsaid = [t for t in j.absent_terms if t.lower() not in j.missing.lower()]
    if unsaid:
        parts.append("Never mentioned in your files: " + ", ".join(unsaid) + ".")
    if j.reworded:
        parts.append("Shown in other words (consider using the posting's wording): " + "; ".join(
            f"{t} \u2190 \"{q}\" [{eid}]" for t, q, eid in j.reworded) + ".")
    return " ".join(parts) or "Part of the requirement."


def to_markdown(judgments: list[Judgment]) -> str:
    out = ["## Strengths"]
    out += [f"- {_label(j)}: \"{j.quote}\" [{j.evidence_id}]" for j in judgments if j.verdict == "strength"] \
        or ["- None found yet."]
    out += ["", "## Partial matches"]
    out += [f"- {_label(j)}: you have \"{j.quote}\" [{j.evidence_id}]. Missing: {_gap_note(j)}"
            for j in judgments if j.verdict == "partial"] or ["- None."]
    out += ["", "## Gaps"]
    out += [f"- {_label(j)}: nothing in your experience relates to this yet."
            for j in judgments if j.verdict == "gap"] or ["- None."]
    todo = [j for j in judgments if j.verdict != "strength"]
    if todo:
        out += ["", "## How to close the gaps"]
        out += [f"- **{j.requirement.text}:** {j.action or 'No suggestion generated; try Build again.'}" for j in todo]
    return "\n".join(out)


# --- The whole thing ------------------------------------------------------------------

def search_text(requirement: Requirement, candidate_vocab: set[str]) -> str:
    """The requirement plus the candidate's own words for what it asks.

    The posting says "experiment design", the resume says "A/B testing", and
    the embedding model barely connects the two (it ranked the A/B testing
    chunk 4th of 8). Adding "A/B testing" to the query fixes that.
    """
    found = [w for ws in terms.related_shown(requirement.text, candidate_vocab).values() for w in ws]
    return f"{requirement.text} ({', '.join(dict.fromkeys(found))})" if found else requirement.text


def run(posting: str, index: VectorIndex, evidence: list[tuple[Chunk, float]], candidate_texts: list[str]):
    """Generator: yields progress messages, returns a Critique.

    `evidence` is the packet's numbered evidence list. Chunks a requirement
    retrieves that aren't in it yet are appended, so every [E#] in the critique
    points at a row of the "Evidence used" tab.
    """
    yield "Reading the job posting's requirements..."
    requirements = extract_requirements(posting)
    if not requirements:
        return Critique([], "Couldn't find any requirements in the posting.")

    candidate_vocab = terms.vocabulary(candidate_texts)
    queries = llm.embed([search_text(r, candidate_vocab) for r in requirements], kind="query")

    # The judge sees its chunks in the order they appear in the candidate's
    # files, not by score: with the same 3 chunks and the same quote, the 4B
    # judge said "partial" in one order and "gap" in another, so a retrieval
    # tweak that only reshuffled them flipped the verdict.
    position = {id(c): n for n, c in enumerate(index.chunks)}

    def ids_for(results) -> list[str]:
        ids = []
        for chunk, score in sorted(results, key=lambda hit: position[id(hit[0])]):
            pos = next((n for n, (c, _s) in enumerate(evidence) if c is chunk), None)
            if pos is None:
                evidence.append((chunk, score))
                pos = len(evidence) - 1
            ids.append(f"E{pos + 1}")
        return ids

    judgments, judged_ids = [], []
    for i, (requirement, query) in enumerate(zip(requirements, queries), start=1):
        yield f"Checking requirement {i} of {len(requirements)}..."
        ids = ids_for(index.search(query, PER_REQUIREMENT_K))
        judged_ids.append(ids)
        chunks = {f"E{n}": c for n, (c, _s) in enumerate(evidence, start=1)}
        try:
            raw = llm.chat_json(prompts.JUDGE_REQUIREMENT, _judge_message(requirement, ids, chunks),
                                _JUDGE_SCHEMA)
        except llm.OutOfRoom:
            raw = {"verdict": "gap"}
        judgments.append(check_judgment(raw, requirement, {k: chunks[k] for k in ids}, candidate_vocab))

    yield "Looking for skills you describe in other words..."
    todo = sorted({t for j in judgments for t in rescue_terms(j)})
    term_ids = {}
    if todo:
        queries = [search_text(Requirement(t), candidate_vocab) for t in todo]
        for term, vector in zip(todo, llm.embed(queries, kind="query")):
            term_ids[term] = ids_for(index.search(vector, TERM_K))
    for j, ids in zip(judgments, judged_ids):
        rescue(j, ids, {f"E{n}": c for n, (c, _s) in enumerate(evidence, start=1)}, term_ids)

    yield "Suggesting how to close the gaps..."
    add_actions(judgments)
    return Critique(judgments, to_markdown(judgments))
