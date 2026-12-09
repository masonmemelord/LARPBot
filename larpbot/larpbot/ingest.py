"""Turn uploaded files (PDF, DOCX, TXT/MD) into plain text.

Everything happens in memory. The caller is responsible for deleting the
temp file the UI framework created.

PDF text extraction is messy: bullets come out as odd glyphs (\\x7f, \\uf0b7,
●) and every visual line wrap becomes a hard newline, so one bullet can end
up split across several lines. clean_text() repairs both, so the chunker
sees one bullet per line, each starting with "- ".
"""

import re
from pathlib import Path

from docx import Document
from pypdf import PdfReader

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}

# Glyphs that PDF and Word exporters use for bullet points.
BULLET_GLYPHS = "\x7f•●◦▪■‣⁃∙·*"
_BULLET_RE = re.compile(rf"^\s*[{re.escape(BULLET_GLYPHS)}]\s*")
_SENTENCE_END = (".", "!", "?", ":")


def normalize_bullet(line: str) -> str:
    """'\\x7f Built X' -> '- Built X'. Leaves non-bullet lines unchanged."""
    if _BULLET_RE.match(line):
        return "- " + _BULLET_RE.sub("", line, count=1).strip()
    if line.lstrip().startswith("- "):
        return "- " + line.lstrip()[2:].strip()
    return line


def clean_text(text: str, unwrap: bool = True) -> str:
    """Normalize bullets to '- ' and (optionally) re-join wrapped bullet lines.

    Unwrap rule: inside a bullet, a following line is a continuation when it
    isn't a new bullet, isn't blank, isn't an ALL-CAPS heading, and the bullet
    so far doesn't end a sentence. Lines outside bullets (titles, dates) are
    never joined, so job titles don't get glued onto each other.
    """
    out: list[str] = []
    in_bullet = False
    for raw in text.splitlines():
        line = normalize_bullet(raw.rstrip())
        stripped = line.strip()
        is_new_bullet = stripped.startswith("- ")
        if (
            unwrap
            and in_bullet
            and stripped
            and not is_new_bullet
            and not stripped.isupper()
            and not out[-1].endswith(_SENTENCE_END)
        ):
            out[-1] += " " + stripped
            continue
        out.append(line)
        in_bullet = is_new_bullet
    return "\n".join(out)


def read_file(path: str | Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(path)
        raw = "\n".join((page.extract_text() or "") for page in reader.pages)
        return clean_text(raw, unwrap=True)
    if suffix == ".docx":
        # Word paragraphs aren't hard-wrapped; only bullets need fixing.
        return clean_text("\n".join(p.text for p in Document(path).paragraphs), unwrap=False)
    if suffix in {".txt", ".md"}:
        return clean_text(path.read_text(encoding="utf-8", errors="replace"), unwrap=False)
    raise ValueError(f"Unsupported file type {suffix!r}. Use one of {sorted(SUPPORTED)}.")
