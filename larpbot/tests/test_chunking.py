import re
from pathlib import Path

import pytest

from larpbot.chunking import Chunk, chunk_text

SAMPLE = (Path(__file__).parent / "fixtures" / "sample_resume.txt").read_text()


def words(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.lower()))


@pytest.mark.parametrize("max_chars", [200, 500])
def test_chunks_are_nonempty_and_bounded(max_chars):
    chunks = chunk_text(SAMPLE, max_chars=max_chars)
    assert chunks, "expected at least one chunk"
    for c in chunks:
        assert isinstance(c, Chunk)
        assert c.text.strip(), "empty chunk"
        assert len(c.text) <= max_chars, f"chunk is {len(c.text)} chars:\n{c.text}"


def test_no_content_lost():
    chunks = chunk_text(SAMPLE, max_chars=200)
    # Headings may live in metadata (chunk.section) instead of the text.
    covered = set().union(*(words(c.text) | words(c.section) for c in chunks))
    missing = words(SAMPLE) - covered
    assert not missing, f"words missing from every chunk: {sorted(missing)[:20]}"


def test_sections_are_tagged():
    chunks = chunk_text(SAMPLE)
    project_chunks = [c for c in chunks if "TrailMix" in c.text]
    assert project_chunks, "the TrailMix project should be in some chunk"
    assert all("project" in c.section.lower() for c in project_chunks)

    job_chunks = [c for c in chunks if "Northwind" in c.text]
    assert all("experience" in c.section.lower() for c in job_chunks)


def test_entries_are_not_merged():
    """Each job/project is its own unit of evidence (see Lesson 1)."""
    chunks = chunk_text(SAMPLE)
    for a, b in [("Northwind", "Contoso"), ("TrailMix", "Sentiment Classifier")]:
        both = [c for c in chunks if a in c.text and b in c.text]
        assert not both, f"{a!r} and {b!r} ended up in the same chunk:\n{both[0].text}"


def test_bullets_keep_their_entry_title():
    """A bullet should never be separated from the job it belongs to."""
    chunks = chunk_text(SAMPLE)
    [chunk] = [c for c in chunks if "pricing analysis" in c.text]
    assert "Contoso" in chunk.text


def test_single_long_line_still_bounded():
    blob = "word " * 400  # 2000 chars, no newlines, no headings
    chunks = chunk_text(blob, max_chars=300)
    assert all(len(c.text) <= 300 for c in chunks)
    assert sum(c.text.count("word") for c in chunks) >= 400

@pytest.mark.parametrize("max_chars", [200, 500])
def test_entries_split_without_blank_lines(max_chars):
    resume = "\n".join([
        "EXPERIENCE",
        "Northwind",
        "Software Engineer",
        "- Built pricing analysis dashboards",
        "Contoso",
        "Data Analyst",
        "- Developed sales forecasting models",
    ])

    chunks = chunk_text(resume, max_chars=max_chars)

    northwind = [c for c in chunks if "Northwind" in c.text]
    assert northwind
    assert any("pricing analysis" in c.text for c in northwind)

    contoso = [c for c in chunks if "Contoso" in c.text]
    assert contoso
    assert any("sales forecasting" in c.text for c in contoso)

    assert not [c for c in chunks if "Northwind" in c.text and "Contoso" in c.text]
