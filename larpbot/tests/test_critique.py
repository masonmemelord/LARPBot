"""Critique checks that don't need Ollama: the code that overrules the judge."""

from larpbot import critique, terms
from larpbot.chunking import Chunk
from larpbot.critique import Judgment, Requirement, check_judgment, find_quote, to_markdown

CHUNKS = {
    "E1": Chunk("Data Analyst, Northwind Logistics (2023 - Present)\n"
                "- Automated weekly reporting with SQL and Airflow, saving the ops team about 6 hours a week.",
                "experience"),
    "E2": Chunk("Resume Sentiment Classifier\n"
                "- Logistic regression written from scratch in numpy, 80% test accuracy on labeled reviews.",
                "projects"),
}
VOCAB = terms.vocabulary([c.text for c in CHUNKS.values()])


def judge(raw, text="Build data pipelines", req_terms=()):
    return check_judgment({"asked_for": list(req_terms), **raw}, Requirement(text), CHUNKS, VOCAB)


def test_quote_must_really_be_in_the_evidence():
    assert find_quote("Automated weekly reporting with SQL", CHUNKS) == "E1"
    assert find_quote("automated   weekly REPORTING, with sql", CHUNKS) == "E1"  # spacing/case/punct
    assert find_quote("Logistic regression ... 80% test accuracy", CHUNKS) == "E2"  # trimmed middle
    assert find_quote("Built ETL pipelines in Postgres", CHUNKS) == ""
    assert find_quote("SQL", CHUNKS) == ""  # one word proves nothing


def test_made_up_quote_becomes_a_gap():
    j = judge({"best_evidence_id": "E1", "copied_quote": "Built pipelines into a Postgres warehouse",
               "missing": "", "verdict": "strength"})
    assert j.verdict == "gap"


def test_wrong_evidence_id_is_corrected():
    j = judge({"best_evidence_id": "E2", "copied_quote": "Automated weekly reporting with SQL and Airflow",
               "missing": "", "verdict": "strength"})
    assert j.verdict == "strength" and j.evidence_id == "E1"


def test_key_term_absent_from_candidate_files_cannot_be_a_strength():
    j = judge({"best_evidence_id": "E1", "copied_quote": "Automated weekly reporting with SQL and Airflow",
               "missing": "", "verdict": "strength"},
              "Build data pipelines that feed our models from a Postgres warehouse",
              ["SQL", "Postgres"])
    assert j.verdict == "partial"
    assert j.absent_terms == ["Postgres"]
    assert "Never mentioned in your files: Postgres." in to_markdown([j])


def test_strength_with_something_missing_is_partial():
    j = judge({"best_evidence_id": "E2", "copied_quote": "Logistic regression written from scratch in numpy",
               "missing": "never deployed", "verdict": "strength"})
    assert j.verdict == "partial" and j.missing == "never deployed"


def test_none_means_nothing_missing():
    j = judge({"best_evidence_id": "E1", "copied_quote": "Automated weekly reporting with SQL",
               "missing": "None.", "verdict": "strength"}, "Python and SQL", ["SQL"])
    assert j.verdict == "strength" and j.missing == ""


def test_every_requirement_lands_in_exactly_one_section():
    reqs = [Requirement(f"Requirement {i}") for i in range(3)]
    md = to_markdown([
        Judgment(reqs[0], "strength", "E1", "Automated weekly reporting"),
        Judgment(reqs[1], "partial", "E2", "Logistic regression", "no AUC", "Learn AUC.", ["AUC"]),
        Judgment(reqs[2], "gap", action="Build a Docker project."),
    ])
    sections = md.split("## ")[1:]
    assert [s.splitlines()[0] for s in sections] == [
        "Strengths", "Partial matches", "Gaps", "How to close the gaps"]
    for i, req in enumerate(reqs):
        assert sum(f"**{req.text}**" in s for s in sections[:3]) == 1, req.text
    assert "[E1]" in sections[0] and "AUC" in sections[1]


def test_bulleted_postings_are_read_by_code():
    posting = ("What you'll do\n- Train models in Python\n- Ship them\n"
               "Nice to have\n- Docker\n\nRequirements\n- SQL\n- Bonus: Kubernetes")
    reqs = critique.extract_requirements(posting)
    assert [(r.text, r.bonus) for r in reqs] == [
        ("Train models in Python", False), ("Ship them", False), ("Docker", True),
        ("SQL", False), ("Bonus: Kubernetes", True)]


def test_prose_posting_goes_to_the_parser_and_is_checked(monkeypatch):
    posting = "We need someone with 1-3 years with Python and SQL who has used Docker."
    monkeypatch.setattr(critique.llm, "chat_json", lambda *a, **k: {"requirements": [
        {"text": "1-3 years with Python and SQL", "bonus": False},
        {"text": "Leadership of a team of fifty engineers", "bonus": False},  # never said
    ]})
    assert [r.text for r in critique.extract_requirements(posting)] == ["1-3 years with Python and SQL"]


def test_judge_terms_must_be_short_and_from_the_requirement():
    req = Requirement("Hands-on experience with Postgres and SQL")
    check_judgment({"asked_for": ["Postgres", "SQL", "Hands-on experience with Postgres and SQL", "Snowflake"],
                    "best_evidence_id": "", "copied_quote": "", "missing": "", "verdict": "gap"}, req, CHUNKS, VOCAB)
    assert req.terms == ["Postgres", "SQL"]


def test_alternatives_need_only_one_match():
    j = check_judgment({"asked_for": ["SQL", "Postgres"], "best_evidence_id": "E1",
                        "copied_quote": "Automated weekly reporting with SQL and Airflow", "missing": "",
                        "verdict": "strength"},
                       Requirement("SQL or Postgres"), CHUNKS, VOCAB)
    assert j.verdict == "strength"


def test_never_mentioned_lists_each_missing_word_once():
    j = judge({"best_evidence_id": "E1", "copied_quote": "Automated weekly reporting with SQL and Airflow",
               "missing": "monitoring", "verdict": "partial"},
              "Feed models from a Postgres warehouse with monitoring",
              ["Postgres warehouse", "Postgres", "monitoring"])
    assert j.absent_terms == ["Postgres", "monitoring"]
    assert "Missing: monitoring. Never mentioned in your files: Postgres." in to_markdown([j])


def test_rescue_asks_the_subagent_for_what_the_map_does_not_know(monkeypatch):
    chunks = {"E1": Chunk("Python, SQL, difference-in-differences studies, statistics", "Skills")}
    req = critique.Requirement("Comfort with causal inference and AUC", terms=["causal inference", "AUC"])
    j = critique.Judgment(req, "gap")

    def fake(system, user, schema, **_):
        if "SKILL: causal inference" in user:
            return {"copied_line": "difference-in-differences studies, statistics", "shows_it": "yes"}
        return {"copied_line": "Python", "shows_it": "yes"}  # one word: not a real quote
    monkeypatch.setattr(critique.llm, "chat_json", fake)
    critique.rescue(j, ["E1"], chunks)
    assert j.verdict == "partial" and j.quote == "difference-in-differences studies, statistics"
    assert j.missing == "AUC"


def test_rescue_uses_the_map_before_the_subagent(monkeypatch):
    chunks = {"E1": Chunk("Python, SQL, A/B testing, statistics", "Skills")}
    req = critique.Requirement("Comfort with experiment design and AUC", terms=["experiment design", "AUC"])
    j = critique.Judgment(req, "gap")
    asked = []

    def fake(system, user, schema, **_):
        asked.append(user.splitlines()[0])
        return {"copied_line": "", "shows_it": "no"}
    monkeypatch.setattr(critique.llm, "chat_json", fake)
    critique.rescue(j, ["E1"], chunks)
    assert j.verdict == "partial" and j.quote == "A/B testing" and j.missing == "AUC"
    assert asked == ["SKILL: AUC"]  # experiment design was settled by the map


def test_rescue_ignores_made_up_quotes(monkeypatch):
    chunks = {"E1": Chunk("Python, SQL", "Skills")}
    req = critique.Requirement("Docker", terms=["Docker"])
    j = critique.Judgment(req, "gap")
    monkeypatch.setattr(critique.llm, "chat_json",
                        lambda *a, **k: {"copied_line": "deployed containers to AWS", "shows_it": "yes"})
    critique.rescue(j, ["E1"], chunks)
    assert j.verdict == "gap"


def _judge(text, **raw):
    chunks = {"E1": Chunk("Python, SQL, Git, A/B testing", "skills"), "E2": Chunk("github.com/someone", "")}
    raw = {"asked_for": [], "best_evidence_id": "E1", "missing": "", "verdict": "strength", **raw}
    return check_judgment(raw, Requirement(text), chunks, terms.vocabulary(c.text for c in chunks.values()))


def test_one_word_quote_counts_only_if_the_requirement_names_it():
    assert _judge("Experience with Git", copied_quote="Git").verdict == "strength"
    assert _judge("Experience with Docker", copied_quote="Git").verdict == "gap"
    assert find_quote("git", {"E2": Chunk("github.com/someone")}, asked="Git") == ""


def test_one_of_several_choices_is_a_strength():
    text = "Proficiency in one or more of C++, Python, or JavaScript"
    assert critique.alternatives(text) == ["C++", "Python", "JavaScript"]
    assert _judge(text, copied_quote="Python, SQL", missing="C++, JavaScript", verdict="partial").verdict == "strength"


def test_choices_do_not_excuse_other_missing_parts():
    text = "Python or Java and Kubernetes"
    assert _judge(text, copied_quote="Python, SQL", missing="Kubernetes", verdict="partial").verdict == "partial"
    text = "5+ years of Python or Java"
    assert _judge(text, copied_quote="Python, SQL", missing="5+ years", verdict="partial").verdict == "partial"


SKILLS = {"E3": Chunk("Python, SQL, pandas, scikit-learn, numpy, Airflow, Tableau, Git, statistics, A/B testing",
                      "skills")}
EXPERIMENTS = "Comfort with experiment design and evaluation metrics (precision/recall, AUC)"


def test_gap_with_a_quote_that_shows_the_requirement_becomes_partial():
    # The judge copied "A/B testing" for experiment design, then said gap.
    raw = {"best_evidence_id": "E3", "copied_quote": "A/B testing",
           "missing": "experiment design, precision, recall, AUC", "verdict": "gap"}
    j = check_judgment(raw, Requirement(EXPERIMENTS), SKILLS, terms.vocabulary([SKILLS["E3"].text]))
    assert j.verdict == "partial" and j.evidence_id == "E3"
    assert j.missing == "precision, recall, AUC"


def test_gap_stays_a_gap_without_a_related_quote():
    unrelated = judge({"best_evidence_id": "E1", "copied_quote": "Automated weekly reporting with SQL",
                       "missing": "Docker", "verdict": "gap"}, "Experience with Docker")
    assert unrelated.verdict == "gap"
    made_up = check_judgment({"best_evidence_id": "E3", "copied_quote": "ran A/B tests weekly",
                              "missing": "", "verdict": "gap"},
                             Requirement(EXPERIMENTS), SKILLS, terms.vocabulary([SKILLS["E3"].text]))
    assert made_up.verdict == "gap"
