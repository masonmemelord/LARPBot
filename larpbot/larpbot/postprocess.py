"""Clean up each generated section, then run the guardrails on it.

    raw LLM text ──clean──> text the user sees ──guardrails──> warnings

Cleaning fixes plumbing leaks (evidence IDs in a cover letter, "[Your Name]").
The guardrails don't change the text: they list anything the user must check,
because a flagged number might still be true, and only the user knows.
"""

import re

from .guardrails import find_unsupported_numbers, find_unsupported_urls

# Sections where [E#] citations are wanted. Everywhere else they're a leak.
KEEPS_EVIDENCE_IDS = {"critique"}

# "[E3]", "[E2, E5]", "(E3)", "(evidence E3)", with the space in front of it.
_EVIDENCE_ID = re.compile(
    r"\s*[\[(]\s*(?:evidence\s+)?E\d+(?:\s*,\s*E\d+)*\s*[\])]", re.IGNORECASE
)
_NAME_PLACEHOLDER = re.compile(r"\[(?:your|candidate'?s?)\s+(?:full\s+)?name\]", re.IGNORECASE)
# Anything else the model left for the user to fill in, e.g. "[Hiring Manager's Name]".
_PLACEHOLDER = re.compile(r"\[(?!E\d)[A-Z][^\[\]\n]{1,40}\](?!\()")
# "1. " / "2) " at the start of a Markdown list line: numbering, not a claim.
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)


def strip_evidence_ids(text: str) -> str:
    return _EVIDENCE_ID.sub("", text)


def fill_name(text: str, name: str) -> str:
    return _NAME_PLACEHOLDER.sub(name.strip(), text) if name.strip() else text


def clean(section: str, text: str, name: str = "") -> str:
    if section not in KEEPS_EVIDENCE_IDS:
        text = strip_evidence_ids(text)
    return fill_name(text, name)


def warnings(text: str, sources: list[str]) -> list[str]:
    """Everything in `text` the user should check before sending."""
    found = []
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
