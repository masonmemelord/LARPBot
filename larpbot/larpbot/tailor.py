"""Tailor the resume in code, so emphasis changes but facts can't.

A 4B model asked to "reorder and tailor" a whole resume just copies it. So:

    posting requirements + bullets ──embed──> relevance score per bullet
    each bullet ──small LLM call──> reworded for its best-matching requirement,
        kept only if code finds no new fact, number, or skill in it
    code: best bullets first in each job, best project first, matching skills first
    no summary in the resume? ──small LLM call──> checked word by word, or left out

Jobs and degrees keep their order: recruiters expect those by date.
"""

import re

from . import claims, guardrails, llm, prompts, terms
from .chunking import is_heading

_BULLET = re.compile(r"^[-*•]\s+")
_SECTION = re.compile(r"^##\s+(.*?)\s*$")


def split_sections(text: str) -> list[tuple[str, list[str]]]:
    """[(heading line, body lines)]. Text above the first heading gets ""."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        if _SECTION.match(line):
            sections.append((line, []))
        else:
            sections[-1][1].append(line)
    return sections


def join_sections(sections: list[tuple[str, list[str]]]) -> str:
    return "\n".join(line for head, body in sections for line in ([head] if head else []) + body).strip()


def _bullet_groups(lines: list[str]) -> list[list[str]]:
    """Each bullet with its indented continuation lines; other lines alone."""
    groups: list[list[str]] = []
    for line in lines:
        if line[:1].isspace() and line.strip() and groups and _BULLET.match(groups[-1][0]):
            groups[-1].append(line)
        else:
            groups.append([line])
    return groups


def sort_bullets(lines: list[str], scores: dict[str, float]) -> list[str]:
    """Most relevant first within each run of bullets. Bullets never change jobs."""
    out, run = [], []

    def flush():
        out.extend(sorted(run, key=lambda g: -scores.get(g[0], 0.0)))
        run.clear()

    for group in _bullet_groups(lines):
        if _BULLET.match(group[0]):
            run.append(group)
        else:
            flush()
            out.append(group)
    flush()
    return [line for group in out for line in group]


def sort_entries(lines: list[str], scores: dict[str, float]) -> list[str]:
    """Whole projects, most relevant first. An entry starts at the first
    non-bullet line after a bullet, the same rule the chunker uses."""
    entries: list[list[list[str]]] = [[]]
    seen_bullet = False
    for group in _bullet_groups(lines):
        if not group[0].strip():
            continue
        is_bullet = bool(_BULLET.match(group[0]))
        if seen_bullet and not is_bullet:
            entries.append([])
            seen_bullet = False
        seen_bullet = seen_bullet or is_bullet
        entries[-1].append(group)
    # Without a title line on every entry the boundaries are a guess: leave it.
    if len(entries) < 2 or any(not e or _BULLET.match(e[0][0]) for e in entries):
        return lines
    entries.sort(key=lambda e: -max((scores.get(g[0], 0.0) for g in e), default=0.0))
    out: list[str] = []
    for entry in entries:
        out += [line for group in entry for line in group] + [""]
    return out


def sort_skills(lines: list[str], posting_vocab: set[str]) -> list[str]:
    """Skills the posting names go first in their own line. Nothing is added."""
    out = []
    for line in lines:
        label, sep, rest = line.rpartition(":")
        tail = re.match(r"\**\s*", rest).group()
        items = [i.strip() for i in rest[len(tail):].split(",")]
        if len(items) < 2 or "(" in rest:  # "AWS (S3, EC2)" would be cut in half
            out.append(line)
            continue
        named = [i for i in items if terms.words(i) and not terms.missing_words(i, posting_vocab)]
        out.append(label + sep + tail + ", ".join(named + [i for i in items if i not in named]))
    return out


def match_bullets(text: str, targets: list[str]) -> tuple[dict[str, float], dict[str, str]]:
    """({bullet: similarity to the requirement it fits best}, {bullet: that requirement})."""
    bullets = [line for line in dict.fromkeys(text.splitlines()) if _BULLET.match(line)]
    targets = [t for t in targets if t.strip()]
    if not bullets or not targets:
        return {}, {}
    b = llm.embed([_BULLET.sub("", x) for x in bullets], kind="document")
    t = llm.embed(targets, kind="query")
    b = b / (((b ** 2).sum(axis=1, keepdims=True) ** 0.5) + 1e-9)
    t = t / (((t ** 2).sum(axis=1, keepdims=True) ** 0.5) + 1e-9)
    sims = b @ t.T
    best = {line: targets[i] for line, i in zip(bullets, sims.argmax(axis=1).tolist())}
    return dict(zip(bullets, sims.max(axis=1).tolist())), best


# The only words an edit may add: connectors, and plain verbs that claim no more
# than "built" or "cut" did. Never "led", "designed", "optimized", "team".
EDIT_WORDS = set("""
a an the and to by with in of for from that which using through via while as on into it
built build building developed developing created creating cut cutting reduced reducing
saved saving delivered delivering resulting achieved achieving reaching
""".split())

# One call per bullet, so long resumes only get their most relevant ones edited.
MAX_EDITS = 12

_EDIT_SCHEMA = {"type": "object", "properties": {"rewritten": {"type": "string"}}, "required": ["rewritten"]}
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#%.\-]*", re.I)


def _tokens(text: str) -> list[str]:
    return [t.rstrip(".-") for t in _TOKEN.findall(text)]


def edit_is_safe(old: str, new: str) -> bool:
    """Same facts, different emphasis: nothing added, nothing lost."""
    had, has = _tokens(old), _tokens(new)
    had_low, has_low = {t.lower() for t in had}, {t.lower() for t in has}

    def known(token: str, vocab: set[str]) -> bool:
        if re.search(r"\d", token):
            return token in vocab  # numbers must match exactly
        return terms.has_word(vocab, token)

    if any(t not in EDIT_WORDS and not known(t, had_low) for t in has_low):
        return False
    if any(t not in EDIT_WORDS and not known(t, has_low) for t in had_low):
        return False
    return [t.lower() for t in had] != [t.lower() for t in has]


def edit_bullet(bullet: str, requirement: str) -> str:
    """The bullet reworded to lead with what this requirement cares about, or
    the original if the model can't do it without changing the facts."""
    marker = _BULLET.match(bullet).group()
    old = bullet[len(marker):].strip()
    message = f"REQUIREMENT:\n{requirement}\n\nBULLET:\n{old}"
    for system in (prompts.EDIT_BULLET, prompts.EDIT_BULLET + "\n\n" + prompts.EDIT_STRICTER):
        try:
            data = llm.chat_json(system, message, _EDIT_SCHEMA)
        except llm.OutOfRoom:
            return bullet
        new = _BULLET.sub("", " ".join(str(data.get("rewritten", "")).split()))
        if new and edit_is_safe(old, new):
            return marker + new[0].upper() + new[1:]
    return bullet


def edit_bullets(text: str, scores: dict[str, float], best: dict[str, str]) -> tuple[str, list[str]]:
    """Edit the most relevant bullets. Returns (text, before/after notes)."""
    lines, notes = text.splitlines(), []
    chosen = set(sorted(scores, key=lambda b: -scores[b])[:MAX_EDITS])
    for i, line in enumerate(lines):
        wraps = i + 1 < len(lines) and lines[i + 1][:1].isspace() and lines[i + 1].strip()
        if line not in chosen or line not in best or wraps:
            continue
        new = edit_bullet(line, best[line])
        if new != line:
            lines[i] = new
            notes.append(f"Edited: \"{_BULLET.sub('', line).strip()}\" \u2192 \"{_BULLET.sub('', new)}\"")
    return "\n".join(lines), notes


def matching_skills(sections: list[tuple[str, list[str]]], posting_vocab: set[str]) -> list[str]:
    """Skills from the candidate's own skills section that the posting names."""
    found: list[str] = []
    for head, body in sections:
        if "skill" not in head.lower():
            continue
        for line in body:
            for item in line.rpartition(":")[2].split(","):
                item = item.strip(" *()-")
                if terms.words(item) and not terms.missing_words(item, posting_vocab) and item not in found:
                    found.append(item)
    return found[:5]


def summary_is_grounded(summary: str, resume: str, goals: str, title: str) -> bool:
    """Every number is the candidate's, and at most one content word is new."""
    if not summary or len(summary.split()) > 70:
        return False
    # "Three years" + "built a model" became "three years building models": true
    # words, false claim. A word check can't see that, so no durations at all.
    if re.search(r"\byears?\b", summary, re.I):
        return False
    if guardrails.find_unsupported_numbers(summary, [resume, goals, title]):
        return False
    known = terms.vocabulary([resume, goals, title])
    new = {w for w in terms.words(summary)
           if len(w) > 3 and w not in claims.FILLER and not terms.has_word(known, w)}
    return len(new) <= 1


def own_summary(resume: str) -> str:
    """The candidate's own summary text, or "" if their resume has none."""
    found, inside = [], False
    for line in resume.splitlines():
        line = line.strip()
        bare = line.strip("#*: ").lower()
        if is_heading(line) or line.startswith("#"):
            inside = any(k in bare for k in ("summary", "objective", "profile"))
        elif inside and line:
            found.append(line)
    return " ".join(found)


def write_summary(resume: str, goals: str, title: str, top: list[str]) -> str:
    """A summary aimed at this job, or "" if the model wouldn't stay grounded."""
    message = (f"TARGET JOB: {title}\n\nCANDIDATE GOALS:\n{goals.strip() or '(none)'}\n\n"
               "MOST RELEVANT EXPERIENCE:\n" + "\n".join(top) + f"\n\nRESUME:\n{resume.strip()}")
    for _ in range(2):
        try:
            text = " ".join(llm.chat(prompts.SUMMARY, message, temperature=0.2).split()).strip("\"' ")
        except llm.OutOfRoom:
            return ""
        if summary_is_grounded(text, resume, goals, title):
            return text
    return ""


def tailor(text: str, resume: str, posting: str, goals: str, targets: list[str]) -> tuple[str, list[str]]:
    """Edit and reorder the model's copy of the resume for this posting.
    Returns (text, notes on every edit, so the user can check them)."""
    title = next((line.strip() for line in posting.splitlines() if line.strip()), "")
    scores, best = match_bullets(text, targets or [posting])
    posting_vocab = terms.vocabulary([posting])
    sections = split_sections(text)
    for i, (head, body) in enumerate(sections):
        name = head.lower()
        if "skill" in name:
            body = sort_skills(body, posting_vocab)
        elif "summary" not in name:
            body = sort_bullets(body, scores)
            if "project" in name:
                body = sort_entries(body, scores)
        sections[i] = (head, body)

    top = sorted(scores, key=lambda b: -scores[b])[:3]
    # Their own words beat a rewrite that might blend two facts into a false one.
    summary = own_summary(resume) or write_summary(resume, goals, title, top)
    skills = matching_skills(sections, posting_vocab)
    if len(skills) >= 2:  # assembled by code from their own skills list
        summary = f"{summary} Most relevant skills for this role: {', '.join(skills)}.".strip()
    if summary:
        sections = [s for s in sections
                    if not any(k in s[0].lower() for k in ("summary", "objective", "profile"))]
        at = next((i for i, (head, _b) in enumerate(sections) if head), len(sections))
        sections.insert(at, ("## Summary", [summary, ""]))
    else:  # the model may have made one up while copying the resume
        sections = [s for s in sections if "summary" not in s[0].lower()]
    return edit_bullets(join_sections(sections), scores, best)
