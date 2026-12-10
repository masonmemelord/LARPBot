"""Build an application packet: index -> retrieve -> generate.

    resume + extra docs ──chunk_text──> chunks ──embed──> VectorIndex
    job posting ──embed(query)──> search ──> top-k evidence
    evidence + posting + goals ──LLM x4──> resume / critique / letter / outreach
    each section ──postprocess──> cleaned text + "check before sending" warnings
"""

from . import llm, postprocess, prompts
from .chunking import Chunk, chunk_text
from .config import MAX_CHUNK_CHARS, TOP_K
from .retrieval import VectorIndex

Evidence = list[tuple[Chunk, float]]


def build_index(texts: list[str]) -> VectorIndex:
    chunks = [c for t in texts if t.strip() for c in chunk_text(t, MAX_CHUNK_CHARS)]
    if not chunks:
        raise ValueError("No text found in the uploaded files.")
    vectors = llm.embed([c.text for c in chunks], kind="document")
    return VectorIndex(chunks, vectors)


def retrieve_evidence(index: VectorIndex, posting: str, k: int = TOP_K) -> Evidence:
    # First version: embed the whole posting as one query.
    # (We'll measure whether per-requirement queries do better later.)
    query = llm.embed([posting], kind="query")[0]
    return index.search(query, k)


def format_evidence(evidence: Evidence) -> str:
    return "\n\n".join(
        f"[E{i}] ({chunk.section or 'General'})\n{chunk.text}"
        for i, (chunk, _score) in enumerate(evidence, start=1)
    )


# Each section: (title, system prompt, whether it needs the full resume)
SECTIONS = {
    "resume": ("Tailored resume", prompts.TAILORED_RESUME, True),
    "critique": ("Strengths & gaps", prompts.CRITIQUE, False),
    "cover_letter": ("Cover letter & answers", prompts.COVER_LETTER, False),
    "outreach": ("Outreach drafts", prompts.OUTREACH, False),
}


def generate_section(
    name: str, posting: str, goals: str, evidence: Evidence, resume: str, candidate: str = ""
) -> str:
    _title, system, needs_resume = SECTIONS[name]
    message = prompts.user_message(
        posting, goals, format_evidence(evidence), resume if needs_resume else "", candidate
    )
    return llm.chat(system, message, temperature=TEMPERATURE.get(name, 0.3))


# Rewriting a whole resume is copying with edits: randomness only drops or
# alters entries (see eval/fabrications-after-2026-12-09.md), so keep it low.
TEMPERATURE = {"resume": 0.1}


def build_section(
    name: str, posting: str, goals: str, evidence: Evidence, resume: str,
    extras: list[str] = (), candidate: str = "",
) -> tuple[str, list[str]]:
    """Generate one section, clean it, and check it. Returns (text, warnings).

    The guardrails check against everything the user gave us, not just the
    evidence this section saw: a true fact from the full resume isn't a fabrication.
    """
    raw = generate_section(name, posting, goals, evidence, resume, candidate)
    text = postprocess.clean(name, raw, candidate)
    if name == "resume":
        text = postprocess.with_header(text, resume)
    sources = [resume, *extras, posting, goals, candidate]
    titles = postprocess.entry_titles(resume, MAX_CHUNK_CHARS) if name == "resume" else []
    found = postprocess.warnings(text, sources, titles) + postprocess.length_warnings(name, text)
    return text, found
