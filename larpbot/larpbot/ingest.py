"""Turn uploaded files (PDF, DOCX, TXT/MD) into plain text.

Everything happens in memory. The caller is responsible for deleting the
temp file the UI framework created.
"""

from pathlib import Path

from docx import Document
from pypdf import PdfReader

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


def read_file(path: str | Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(path)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".docx":
        return "\n".join(p.text for p in Document(path).paragraphs)
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"Unsupported file type {suffix!r}. Use one of {sorted(SUPPORTED)}.")
