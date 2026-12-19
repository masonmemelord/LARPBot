"""Build an application packet: index -> retrieve -> critique -> write -> guard.

    resume + extra docs ──chunk_text──> chunks ──embed──> VectorIndex
    job posting ──embed(query)──> search ──> top-k evidence
    posting + index ──critique subagents──> strengths / partial matches / gaps
    posting minus the lines the candidate doesn't meet + verified matches
        + evidence ──LLM x3──> resume / cover letter / outreach
    each section ──postprocess──> cleaned text
                 ──claims.guard──> posting keywords claimed as experience, rewritten
                 ──guardrails──> "check before sending" warnings

The critique runs first because the writers use it: they only see posting
lines the candidate actually meets, so there are fewer posting keywords to
copy into claims (see claims.py).
"""

from . import claims, critique, llm, postprocess, prompts, tailor, terms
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
    # The writers get evidence for the posting as a whole; the critique
    # retrieves again for each requirement on its own (critique.run).
    query = llm.embed([posting], kind="query")[0]
    return index.search(query, k)


def format_evidence(evidence: Evidence) -> str:
    return "\n\n".join(
        f"[E{i}] ({chunk.section or 'General'})\n{chunk.text}"
        for i, (chunk, _score) in enumerate(evidence, start=1)
    )


# Each section: (title, system prompt, whether it needs the full resume).
# Dict order is tab order; the critique is generated first (see build_packet).
SECTIONS = {
    "resume": ("Tailored resume", prompts.TAILORED_RESUME, True),
    "critique": ("Strengths & gaps", None, False),
    "cover_letter": ("Cover letter & answers", prompts.COVER_LETTER, False),
    "outreach": ("Outreach drafts", prompts.OUTREACH, False),
}
WRITERS = [name for name, (_t, prompt, _r) in SECTIONS.items() if prompt]

# Rewriting a whole resume is copying with edits: randomness only drops or
# alters entries (see eval/fabrications-after-2026-12-09.md), so keep it low.
TEMPERATURE = {"resume": 0.1}


def posting_for_writers(posting: str, crit: critique.Critique | None) -> str:
    """The posting without the lines the candidate doesn't fully meet.

    A model can't copy "Postgres" into a claim if it never sees it. Only lines
    that are mostly one partial/gap requirement go; prose about the company
    stays, so "Why this company?" still has something to work with.
    """
    if not crit:
        return posting
    unmet = [terms.words(j.requirement.text) for j in crit.judgments if j.verdict != "strength"]
    kept = []
    for line in posting.splitlines():
        line_words = terms.words(line)
        # The parser may split one line into several requirements ("Docker,
        # cloud, or X"), so pool the words of every unmet one found in the line.
        covered: set[str] = set()
        for req_words in filter(None, unmet):
            if sum(terms.has_word(set(line_words), w) for w in req_words) / len(req_words) >= 0.7:
                covered.update(req_words)
        if line_words and sum(terms.has_word(covered, w) for w in line_words) / len(line_words) >= 0.5:
            continue
        kept.append(line)
    return "\n".join(kept)


def verified_matches(crit: critique.Critique | None) -> str:
    """Strengths only: their key terms are all in the candidate's own files."""
    if not crit:
        return ""
    return "\n".join(f"- {j.requirement.text} <- \"{j.quote}\"" for j in crit.by("strength"))


def generate_section(
    name: str, posting: str, goals: str, evidence: Evidence, resume: str,
    candidate: str = "", matches: str = "",
) -> str:
    _title, system, needs_resume = SECTIONS[name]
    message = prompts.user_message(
        posting, goals, format_evidence(evidence), resume if needs_resume else "", candidate, matches
    )
    return llm.chat(system, message, temperature=TEMPERATURE.get(name, 0.3))


def build_section(
    name: str, posting: str, goals: str, evidence: Evidence, resume: str,
    extras: list[str] = (), candidate: str = "", crit: critique.Critique | None = None,
) -> tuple[str, list[str]]:
    """Generate one writer section, clean it, guard it, check it. Returns (text, warnings).

    The guardrails check against everything the user gave us, not just the
    evidence this section saw: a true fact from the full resume isn't a fabrication.
    """
    raw = generate_section(
        name, posting_for_writers(posting, crit), goals, evidence, resume, candidate,
        verified_matches(crit),
    )
    text = postprocess.clean(name, raw, candidate)

    candidate_texts = [resume, *extras]
    words = claims.guard_words(posting, candidate_texts, crit.posting_terms if crit else [])
    text, notes = claims.guard(text, words, format_evidence(evidence), goals)

    edits: list[str] = []
    if name == "resume":
        targets = [j.requirement.text for j in crit.judgments] if crit else []
        text, edits = tailor.tailor(text, resume, posting, goals, targets)
        text = postprocess.with_header(text, resume)
    sources = [resume, *extras, posting, goals, candidate]
    titles = postprocess.entry_titles(resume, MAX_CHUNK_CHARS) if name == "resume" else []
    found = notes + postprocess.warnings(text, sources, titles) + postprocess.length_warnings(name, text)
    if name != "resume":  # the resume has its own entry checks and copies the original
        title = next((line.strip() for line in posting.splitlines() if line.strip()), "")
        known = [*candidate_texts, posting, goals, candidate, SECTIONS[name][1]]
        found += claims.invented_detail_warnings(text, known, title)
    return text, found + edits


def build_critique_section(
    posting: str, index: VectorIndex, evidence: Evidence, resume: str, extras: list[str] = (),
    goals: str = "", candidate: str = "",
):
    """Generator: yields progress messages, returns (Critique, text, warnings)."""
    crit = yield from critique.run(posting, index, evidence, [resume, *extras])
    sources = [resume, *extras, posting, goals, candidate]
    return crit, crit.markdown, postprocess.warnings(crit.markdown, sources)


def build_packet(resume: str, extras: list[str], posting: str, goals: str = "", candidate: str = ""):
    """Generator for the whole packet. Yields events:

        ("status", message)
        ("evidence", evidence)          # the numbered evidence list, for the table
        ("section", name, text, warnings)
    """
    yield ("status", "Indexing your experience...")
    index = build_index([resume, *extras])

    yield ("status", "Finding the most relevant evidence...")
    evidence = retrieve_evidence(index, posting)
    yield ("evidence", evidence)

    crit = None
    try:
        steps = build_critique_section(posting, index, evidence, resume, extras, goals, candidate)
        while True:
            try:
                yield ("status", f"Strengths & gaps: {next(steps)}")
            except StopIteration as done:
                crit, text, found = done.value
                break
        yield ("evidence", evidence)  # the critique may have added chunks
        yield ("section", "critique", text, found)
    except llm.OutOfRoom as err:
        yield ("section", "critique", f"⚠️ {err}", [])

    for name in WRITERS:
        yield ("status", f"Writing: {SECTIONS[name][0]}...")
        try:
            text, found = build_section(name, posting, goals, evidence, resume, extras, candidate, crit)
        except llm.OutOfRoom as err:
            text, found = f"⚠️ {err}", []
        yield ("section", name, text, found)
