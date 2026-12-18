"""Keyword-copy guard checks that don't need Ollama."""

from pathlib import Path

from larpbot import claims, packet, terms
from larpbot.critique import Critique, Judgment, Requirement

FIXTURES = Path(__file__).parent / "fixtures"
RESUME = (FIXTURES / "sample_resume.txt").read_text()
POSTING = (FIXTURES / "sample_job_posting.txt").read_text()


def test_word_matching_ignores_endings():
    vocab = terms.vocabulary(["Deployed as a Gradio app", "Resume Sentiment Classifier"])
    assert terms.has_word(vocab, "deployment")
    assert terms.has_word(vocab, "classification")
    assert not terms.has_word(vocab, "docker")
    assert terms.words("precision/recall, AUC") == ["precision", "recall", "auc"]
    assert terms.words("scikit-learn experience") == ["scikit-learn"]


def test_guard_words_are_posting_words_the_candidate_never_used():
    words = claims.guard_words(POSTING, [RESUME], ["Postgres", "healthcare data", "SQL"])
    assert "postgres" in words and "healthcare" in words
    assert "warehouse" not in words  # the resume has "warehouse overstock"
    assert "sql" not in words
    # Capitalized names in the posting body are added even if the parser missed them.
    assert "docker" in words


def test_suspects_are_sentences_using_a_guard_word():
    text = ("## Cover letter\nDear Hiring Team,\n"
            "I built Postgres pipelines at Northwind. I automated reporting with SQL.\n"
            "- Shipped a Docker image")
    suspects = claims.find_suspects(text, ["postgres", "docker"])
    assert suspects == [("I built Postgres pipelines at Northwind.", ["postgres"]),
                        ("- Shipped a Docker image", ["docker"])]


def fake_checker(claimed_phrases, rewrites):
    """A stand-in for the claim-check and rewrite subagents."""
    def chat_json(system, user, schema, **_):
        if "rewrites" in schema["properties"]:
            return {"rewrites": [{"n": n, "text": t} for n, t in enumerate(rewrites, start=1)]}
        sentence = user.split("SENTENCE:\n")[1].split("\n")[0]
        for phrase in claimed_phrases:
            if phrase in sentence:
                return {"about": "candidate's past or skills", "phrase": phrase, "result": "claim"}
        return {"about": "company or job", "phrase": "", "result": "not a claim"}
    return chat_json


def test_guard_rewrites_claims_and_keeps_company_talk(monkeypatch):
    text = ("I built data pipelines in Postgres. I automated reporting with SQL and Airflow.\n"
            "I'm excited by your healthcare work.\n"
            "- Deployed models with Docker")
    monkeypatch.setattr(claims.llm, "chat_json", fake_checker(
        ["pipelines in Postgres", "models with Docker"], ["I built data pipelines with SQL and Airflow.", ""]))
    fixed, notes = claims.guard(text, ["postgres", "healthcare", "docker"], "evidence")
    assert fixed == ("I built data pipelines with SQL and Airflow. I automated reporting with SQL and Airflow.\n"
                     "I'm excited by your healthcare work.")
    assert notes == ["Rewrote a sentence that claimed **postgres**, which isn't in your files.",
                     "Removed a sentence that claimed **docker**, which isn't in your files."]


def test_claim_phrase_must_be_in_the_sentence(monkeypatch):
    def chat_json(system, user, schema, **_):  # says "claim" but quotes words that aren't there
        return {"about": "candidate's past or skills", "phrase": "ten years of Postgres", "result": "claim"}
    monkeypatch.setattr(claims.llm, "chat_json", chat_json)
    assert claims.check_claims([("I want to learn Postgres.", ["postgres"])]) == []


def test_unfixed_claim_is_flagged(monkeypatch):
    monkeypatch.setattr(claims.llm, "chat_json", fake_checker(["Postgres"], ["I have used Postgres daily."]))
    _text, notes = claims.guard("I am a Postgres expert.", ["postgres"], "evidence")
    assert notes == ["\"I have used Postgres daily.\" may still claim **postgres**, which isn't in your files."]


def test_title_line_words_are_not_guarded():
    words = claims.guard_words(POSTING, [RESUME], [])
    assert "lakeside" not in words and "health" not in words  # company, from the title line
    assert "ml" not in words  # "machine learning" is in the resume


def test_writers_never_see_unmet_requirement_lines():
    crit = Critique([
        Judgment(Requirement("1-3 years with Python and SQL"), "strength", "E1", "Python, SQL"),
        Judgment(Requirement("Build data pipelines that feed our models from a Postgres warehouse"), "partial"),
        # The parser splits "Docker, cloud deployment, or healthcare data" into three.
        Judgment(Requirement("Bonus: experience with Docker"), "gap"),
        Judgment(Requirement("cloud deployment"), "partial"),
        Judgment(Requirement("healthcare data"), "gap"),
    ], [])
    shown = packet.posting_for_writers(POSTING, crit)
    assert "1-3 years with Python and SQL" in shown
    assert "Postgres" not in shown
    assert "Docker" not in shown
    assert "four-person ML team" in shown  # company prose stays
    assert packet.verified_matches(crit) == '- 1-3 years with Python and SQL <- "Python, SQL"'


def test_length_check_needs_part_headings():
    from larpbot.postprocess import length_warnings
    no_headings = "## LinkedIn connection note\n" + "Hi there. " * 20 + "\n\nHi, an email.\n\nHi, a follow-up."
    assert length_warnings("outreach", no_headings) == [
        "Couldn't find the email, follow-up part(s): check that every part is there."]


def test_invented_context_is_flagged_but_company_talk_is_not():
    resume = "- Built a demand forecasting model in Python that cut overstock by 12%."
    text = ("I built a demand forecasting model in Python. "
            "The model was trained on historical shipment data. It reduced overstock. "
            "I'm drawn to your practical, real-time scheduling models.")
    found = claims.invented_details(text, [resume], "ML Engineer - Lakeside Health")
    assert [s for s, _ in found] == ["The model was trained on historical shipment data."]
    assert claims.invented_detail_warnings("Lakeside Health builds practical real-time models.",
                                           [resume], "ML Engineer - Lakeside Health") == []
