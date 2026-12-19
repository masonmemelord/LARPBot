"""Clean up each generated section, then run the guardrails on it.

    raw LLM text ──clean──> text the user sees ──guardrails──> warnings

Cleaning fixes plumbing leaks (evidence IDs in a cover letter, "[Your Name]").
The guardrails don't change the text: they list anything the user must check,
because a flagged number might still be true, and only the user knows.
"""

import re

from .chunking import chunk_text, is_heading
from .guardrails import (
    find_missing_entries, find_unsupported_numbers, find_unsupported_urls, over_limit,
)

# Sections where [E#] citations are wanted. Everywhere else they're a leak.
KEEPS_EVIDENCE_IDS = {"critique"}

# "[E3]", "[E2, E5]", "(E3)", "(evidence E3)", with the space in front of it.
_EVIDENCE_ID = re.compile(
    r"\s*[\[(]\s*(?:evidence\s+)?E\d+(?:\s*,\s*E\d+)*\s*[\])]", re.IGNORECASE
)
_NAME_PLACEHOLDER = re.compile(
    r"\[(?:(?:your|candidate'?s?)\s+)?(?:full\s+)?name\]", re.IGNORECASE
)
# Anything else the model left for the user to fill in, e.g. "[Hiring Manager's Name]".
_PLACEHOLDER = re.compile(r"\[(?!E\d)[A-Z][^\[\]\n]{1,40}\](?!\()")
# "1. " / "2) " at the start of a Markdown list line: numbering, not a claim.
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)


def strip_evidence_ids(text: str) -> str:
    return _EVIDENCE_ID.sub("", text)


def fill_name(text: str, name: str) -> str:
    return _NAME_PLACEHOLDER.sub(name.strip(), text) if name.strip() else text


_FENCED = re.compile(r"```(?:markdown|md)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_HEADING = re.compile(r"^#{1,6} ", re.MULTILINE)
_SECTION_HEADING = re.compile(r"^## ", re.MULTILINE)
_NOTES = re.compile(r"\b(notes?|rationale|compliance|alignment|explanation|changes made)\b", re.IGNORECASE)


def strip_wrapper(text: str, starts_with_heading: bool = False) -> str:
    """Drop chatter around the real answer: a ```markdown fence, and (for
    sections that must open with a heading) a "Here's your resume..." intro."""
    fenced = _FENCED.search(text)
    if fenced:
        text = fenced.group(1)
    if starts_with_heading:
        # "Here's your resume:\n---\n<resume>\n---\nKey notes: ..." -> keep the middle.
        lines = text.splitlines()
        rules = [i for i, line in enumerate(lines) if line.strip() == "---"]
        if len(rules) >= 2:
            text = "\n".join(lines[rules[0] + 1 : rules[-1]])
        elif rules:
            # One rule: cut what follows only if it's the model explaining itself.
            after = "\n".join(lines[rules[0] + 1 :]).strip()
            first = after.splitlines()[0] if after else ""
            if _NOTES.search(first):
                text = "\n".join(lines[: rules[0]])
    # Sections are "## ": a "# John Doe" above them is a made-up header, not content.
    heading = _SECTION_HEADING.search(text) or _HEADING.search(text)
    # Only trim a short intro, never real content (a cover letter opens with prose).
    if starts_with_heading and heading and 0 < heading.start() < 300:
        text = text[heading.start():]
    return text.strip()


# "### LinkedIn Note (210 characters)": the model's own counts are often wrong
# (baseline fabrication #5), and length_warnings measures the real ones.
_SELF_COUNT = re.compile(r"\s*\(\s*~?\d+\s*(?:words?|characters?|chars?)\s*\)", re.IGNORECASE)


# Prompt inputs the model sometimes copies out as a section of its own.
_LEAKED_SECTION = re.compile(r"^#{1,6}\s*\**\s*(verified matches|evidence|job posting|candidate goals)\b", re.I)


# The same leak without a heading: "*VERIFIED MATCHES*" on a line of its own.
_LEAKED_LINE = re.compile(r"^[\s*_]*verified matches[\s*_:]*$", re.I)


def drop_leaked_sections(text: str) -> str:
    """Remove a "## Verified Matches" (etc.) section, up to the next heading."""
    out, skipping = [], False
    for line in text.splitlines():
        if _HEADING.match(line):
            skipping = bool(_LEAKED_SECTION.match(line))
        elif _LEAKED_LINE.match(line):
            skipping = True
        if not skipping:
            out.append(line)
    return re.sub(r"\n\s*---\s*$", "", "\n".join(out).strip()).strip()


def clean(section: str, text: str, name: str = "") -> str:
    text = strip_wrapper(text, starts_with_heading=section == "resume")
    if section != "critique":
        text = drop_leaked_sections(text)
    text = _SELF_COUNT.sub("", text)
    if section not in KEEPS_EVIDENCE_IDS:
        text = strip_evidence_ids(text)
    return fill_name(text, name)


# Sections whose entries must all survive a rewrite. Summary and skills get
# reworded on purpose, and the header is checked by the number/URL checks.
_ENTRY_SECTIONS = ("experience", "employment", "work", "project", "education")


def entry_titles(resume: str, max_chars: int) -> list[str]:
    """The first line of each entry, as the chunker found them.

    Skips overflow chunks (they start with a bullet, not a title) and cuts
    a tech-stack tail like "Proxify LLC | Python, TypeScript" down to the name.
    """
    titles = []
    for chunk in chunk_text(resume, max_chars):
        if not any(key in chunk.section.lower() for key in _ENTRY_SECTIONS):
            continue
        first = chunk.text.strip().splitlines()[0] if chunk.text.strip() else ""
        if first and not first.startswith("- "):
            titles.append(first.split(" | ")[0].strip())
    return titles


def resume_header(resume: str) -> str:
    """The name/contact lines above the first section heading, copied as-is.

    The model kept replacing these with "John Doe" or "[Email]" templates, so
    the tailored resume never writes them: code puts the real ones back.
    """
    header = []
    for line in resume.strip().splitlines():
        if is_heading(line.strip()):
            break
        if line.strip():
            header.append(line.strip())
    return "  \n".join(header)


def with_header(resume_text: str, resume: str) -> str:
    header = resume_header(resume)
    # The model sometimes writes the header anyway, even at the bottom.
    repeated = {line.strip() for line in header.splitlines()}
    resume_text = "\n".join(l for l in resume_text.splitlines()
                            if not l.strip() or l.strip("#* ") not in repeated).strip()
    return f"{header}\n\n{resume_text}" if header else resume_text


# The limits each prompt asks for. Parts are listed in the order the prompt
# asks for them; the first part may come with no heading at all.
LIMITS = {
    "cover_letter": [("cover letter", 300, "words"), ("why this company", None, None),
                     ("challenge", None, None)],
    "outreach": [("linkedin", 300, "chars"), ("email", 150, "words"),
                 ("follow-up", 100, "words")],
}


def _part_heading(line: str, names: list[str]) -> str | None:
    """Which part a line starts, if it's a short heading like "## Email..." or "Why this company?"."""
    raw = line.strip()
    # Must look like a heading, so a body line like "Email: jr@example.com" isn't one.
    if not (raw.startswith(("#", "**")) or raw.endswith(("?", ":"))):
        return None
    bare = raw.strip("#*_: ").lower().replace("-", " ")
    if not bare or len(bare) > 80:
        return None
    for name in names:
        if bare.startswith(name.replace("-", " ")):
            return name
        if name == "challenge" and bare.startswith("tell us") and "challenge" in bare:
            return name
    return None


def split_parts(text: str, names: list[str]) -> dict[str, str]:
    """Split a section into its parts by heading. Text before the first heading
    belongs to the first part (models often skip the "## Cover letter" line)."""
    parts, current, lines = {}, names[0], []
    for line in text.splitlines():
        name = _part_heading(line, names)
        if name:
            if "\n".join(lines).strip():
                parts[current] = "\n".join(lines).strip()
            current, lines = name, []
        else:
            lines.append(line)
    if "\n".join(lines).strip():
        parts[current] = "\n".join(lines).strip()
    return parts


def length_warnings(section: str, text: str) -> list[str]:
    spec = LIMITS.get(section, [])
    if not spec:  # resume, critique: no length limits
        return []
    parts = split_parts(text, [name for name, _limit, _unit in spec])
    unmarked = [name for name, _l, _u in spec[1:] if name not in parts]
    if unmarked:
        # Without the headings the parts run together, and any count would be wrong.
        return [f"Couldn't find the {', '.join(unmarked)} part(s): check that every part is there."]
    found = []
    for name, limit, unit in spec:
        if limit is None or name not in parts:
            continue
        over = over_limit(parts[name], limit, unit)
        if over:
            found.append(f"The {name} part is **{over} {unit}** over its {limit}-{unit[:-1]} limit.")
    return found


def warnings(text: str, sources: list[str], titles: list[str] = ()) -> list[str]:
    """Everything in `text` the user should check before sending.

    Pass `titles` (from entry_titles) only for the tailored resume: it's the
    one section that must keep every job, project, and degree.
    """
    found = []
    for title in find_missing_entries(text, list(titles)):
        found.append(f"Entry **{title}** looks missing or changed. Your resume has it.")
    for number in find_unsupported_numbers(_LIST_MARKER.sub("", text), sources):
        found.append(f"Number **{number}** isn't in your resume, files, goals, or the posting.")
    for url in find_unsupported_urls(text, sources):
        found.append(f"Link {url} isn't in anything you gave it. The model can't browse; it may not exist.")
    for placeholder in sorted(set(_PLACEHOLDER.findall(text))):
        found.append(f"Fill in {placeholder} before sending.")
    return found


def format_warnings(found: list[str]) -> str:
    if not found:
        return ""
    lines = "\n".join(f"- {w}" for w in found)
    return f"\n\n---\n**⚠️ Check before sending**\n{lines}"
