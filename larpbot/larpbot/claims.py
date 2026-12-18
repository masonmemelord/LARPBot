"""Catch and fix posting keywords copied into claims about the candidate.

The writers see the job posting, and a small model copies its words into the
output as if they were the candidate's: "experience with Postgres", "my
background in healthcare". Prompt rules alone made it worse (naming a word
primes the model to use it), so this is done in code plus two tiny subagents:

    posting terms the candidate never mentions ──> guard words
    output sentences containing a guard word ──claim-check subagent──> real claims
    real claims ──rewrite subagent──> same sentence without the claim
    still there after the rewrite ──> "check before sending" warning

A sentence that only talks about the company ("your work predicting X") is
left alone: the claim check tells those apart.
"""

import re

from . import llm, prompts, terms

# Most sentences one section sends to the claim checker.
MAX_SENTENCES = 15

# One sentence per call: batched, the 4B model marked nearly everything a claim.
# It must quote the words that make the claim, and code checks that quote.
# Ollama writes fields alphabetically: about -> phrase -> result.
_CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "about": {"type": "string", "enum": ["candidate's past or skills", "company or job", "candidate's goals", "other"]},
        "phrase": {"type": "string"},
        "result": {"type": "string", "enum": ["claim", "not a claim"]},
    },
    "required": ["about", "phrase", "result"],
}

_REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "rewrites": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"n": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["n", "text"],
            },
        }
    },
    "required": ["rewrites"],
}


def guard_words(posting: str, candidate_texts: list[str], posting_terms: list[str] = ()) -> list[str]:
    """Words the posting uses that appear nowhere in the candidate's files.

    `posting_terms` are the skills/tools/fields the critique's parser pulled out
    of the posting. Capitalized names in the posting's body text (tools,
    products) are added by code, in case the parser missed one.
    """
    vocab = terms.vocabulary(candidate_texts)
    # The title line names the role and company: saying those isn't a claim.
    lines = [line for line in posting.splitlines() if line.strip()]
    title = terms.vocabulary(lines[:1])
    found: list[str] = []
    for source in list(posting_terms) + capitalized_names("\n".join(lines[1:])):
        for word in terms.missing_words(source, vocab):
            if word not in found and not terms.has_word(title, word):
                found.append(word)
    return found


# Everyday letter words that say nothing about what the candidate did.
FILLER = set("""
excited excite eager apply applying spent past especially drawn because interest interested
improve improving uses involves involve support supports reduce reduced align aligns aligned
enter entering hope love connect hear thank thanks really truly directly ideally hello
""".split())

# A sentence needs this many unknown words to be flagged: one is usually
# rewording ("reduced" for "cut"); invented context brings several.
MIN_INVENTED = 2

# Sentences about the company or the candidate's wishes may use new words freely.
_NOT_ABOUT_PAST = re.compile(r"\b(you|your|goal|goals|want|hope|eager|excited|love|aspire|"
                             r"interested|ideally|drawn|looking forward|would like)\b", re.I)


def invented_details(text: str, known_texts: list[str], applied_for: str = "") -> list[tuple[str, list[str]]]:
    """(sentence, new words) for sentences that add details found in nothing the user gave us.

    The posting-keyword guard can't see invented context ("trained on historical
    shipment data"): those words aren't in the posting either. A 4B claim checker
    couldn't tell whose model "This model" was, so code decides: a sentence with
    several unknown words that isn't about the company or the candidate's goals
    gets a warning. Pass every input the section saw, its system prompt included.
    """
    known = terms.vocabulary(known_texts)
    company = set(terms.words(applied_for))
    found = []
    for sentence in sentences(text):
        if _NOT_ABOUT_PAST.search(sentence) or company & set(terms.words(sentence)):
            continue
        new = []
        for w in terms.words(sentence):
            if len(w) > 3 and w not in FILLER and not terms.has_word(known, w) and w not in new:
                new.append(w)
        if len(new) >= MIN_INVENTED:
            found.append((sentence, new))
    return found


def invented_detail_warnings(text: str, known_texts: list[str], applied_for: str = "") -> list[str]:
    return [f"\"{s}\" adds details that aren't in your files (**{', '.join(new)}**). Make sure it's true."
            for s, new in invented_details(text, known_texts, applied_for)]


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"(*])")


def capitalized_names(text: str) -> list[str]:
    """Capitalized words that don't start a line or sentence: "Postgres", "AUC"."""
    names = []
    for line in text.splitlines():
        for sentence in _SENTENCE_END.split(line.strip()):
            for word in sentence.split()[1:]:
                word = word.strip(".,;:!?()\"'")
                if word[:1].isupper() and word not in names:
                    names.append(word)
    return names


def sentences(text: str) -> list[str]:
    """Sentences of the body text: headings and blank lines are skipped."""
    found = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped == "---":
            continue
        found.extend(s for s in _SENTENCE_END.split(stripped) if s.strip())
    return found


def find_suspects(text: str, words: list[str]) -> list[tuple[str, list[str]]]:
    """(sentence, guard words in it) for each sentence that uses a guard word."""
    suspects = []
    for sentence in sentences(text):
        hits = [w for w in words if terms.mentions(sentence, w)]
        if hits and sentence not in {s for s, _ in suspects}:
            suspects.append((sentence, hits))
    return suspects[:MAX_SENTENCES]


def _numbered(items: list[tuple[str, list[str]]]) -> str:
    return "\n".join(
        f"{n}. Sentence: {sentence}\n   Terms: {', '.join(hits)}"
        for n, (sentence, hits) in enumerate(items, start=1)
    )


def check_claims(suspects: list[tuple[str, list[str]]], goals: str = "") -> list[tuple[str, list[str]]]:
    """Claim-check subagent, one sentence at a time: keep the real claims."""
    found = []
    for sentence, hits in suspects:
        message = (f"CANDIDATE GOALS (wishes, not experience):\n{goals.strip() or '(none)'}\n\n"
                   f"SENTENCE:\n{sentence}\n\nTERMS: {', '.join(hits)}")
        try:
            data = llm.chat_json(prompts.CHECK_CLAIMS, message, _CHECK_SCHEMA)
        except llm.OutOfRoom:
            found.append((sentence, hits))  # can't tell: flag it for the user
            continue
        phrase = str(data.get("phrase", ""))
        claimed = [w for w in hits if terms.mentions(phrase, w)]
        # A claim needs words that are really in the sentence and use the term.
        if data.get("result") == "claim" and data.get("about") == "candidate's past or skills" \
                and claimed and _normalize(phrase) in _normalize(sentence):
            found.append((sentence, claimed))
    return found


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9+#]+", " ", text.lower()).split())


def rewrite_claims(claims: list[tuple[str, list[str]]], evidence: str) -> dict[str, str]:
    """Rewrite subagent: {original sentence: fixed sentence ("" = drop it)}."""
    if not claims:
        return {}
    message = f"EVIDENCE:\n{evidence}\n\nSENTENCES:\n{_numbered(claims)}"
    try:
        data = llm.chat_json(prompts.REWRITE_CLAIMS, message, _REWRITE_SCHEMA)
    except llm.OutOfRoom:
        return {}
    fixes = {}
    for item in data.get("rewrites", []):
        n = item.get("n")
        if isinstance(n, int) and 1 <= n <= len(claims):
            fixes[claims[n - 1][0]] = " ".join(str(item.get("text", "")).split())
    return fixes


def apply_fixes(text: str, fixes: dict[str, str]) -> str:
    lines, emptied = text.splitlines(), set()
    for old, new in fixes.items():
        for i, line in enumerate(lines):
            if old not in line:
                continue
            if new and old.startswith("- ") and not new.startswith("- "):
                new = "- " + new  # keep a list marker the model dropped
            if new:
                lines[i] = line.replace(old, new, 1)
            else:
                indent = line[: len(line) - len(line.lstrip())]
                lines[i] = indent + " ".join(line.replace(old, "", 1).split())
                if lines[i].strip() in {"", "-", "*"}:
                    emptied.add(i)  # the line lost its only sentence: drop it
            break
    return "\n".join(line for i, line in enumerate(lines) if i not in emptied)


def guard(text: str, words: list[str], evidence: str, goals: str = "") -> tuple[str, list[str]]:
    """Find, check, and fix copied-keyword claims. Returns (text, notes)."""
    if not words:
        return text, []
    claims = check_claims(find_suspects(text, words), goals)
    fixes = rewrite_claims(claims, evidence)
    text = apply_fixes(text, fixes)

    # A rewrite may keep the word in an honest way ("eager to learn X"): ask again.
    kept = [(fixes[s], hits) for s, hits in claims
            if fixes.get(s) and any(terms.mentions(fixes[s], w) for w in hits)]
    still_claims = {s for s, _ in check_claims(kept, goals)}

    notes = []
    for sentence, hits in claims:
        fixed = fixes.get(sentence)
        if fixed is None or fixed == sentence:
            notes.append(f"\"{sentence}\" may claim **{', '.join(hits)}**, which isn't in your files.")
        elif fixed in still_claims:
            notes.append(f"\"{fixed}\" may still claim **{', '.join(hits)}**, which isn't in your files.")
        else:
            what = "Rewrote" if fixed else "Removed"
            notes.append(f"{what} a sentence that claimed **{', '.join(hits)}**, which isn't in your files.")
    return text, notes
