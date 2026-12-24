from larpbot import terms
from larpbot.critique import Requirement, search_text


def missing(term, *candidate_texts):
    return terms.missing_words(term, terms.vocabulary(candidate_texts))


def test_related_words_show_what_the_posting_asks_for():
    assert missing("experiment design", "Skills: SQL, A/B testing") == []
    assert missing("measurable metrics", "defined KPIs with three managers") == ["measurable"]
    assert missing("data pipelines", "Automated data reporting with SQL and Airflow") == []
    assert missing("train and evaluate models", "logistic regression models, 80% test accuracy") == []
    assert missing("explain results to non-technical stakeholders", "Presented to the VP") == []


def test_related_words_only_count_one_way():
    # Saying the general thing doesn't show the specific tool.
    assert missing("Airflow", "Built data pipelines") == ["airflow"]
    assert missing("Postgres", "1-3 years with SQL") == ["postgres"]


def test_unrelated_words_still_missing():
    assert missing("precision/recall, AUC", "80% test accuracy") == ["precision", "recall", "auc"]
    assert missing("Docker, cloud deployment, or healthcare data", "Deployed a data app on Gradio") == \
        ["docker", "cloud", "healthcare"]
    assert missing("healthcare", "health and fitness tracker") == ["healthcare"]


def test_related_words_match_whole_words_only():
    assert missing("stakeholders", "set up a VPN for the office") == ["stakeholders"]
    assert missing("metrics", "kpis") == []
    assert missing("cloud", "loves3d printing") == ["cloud"]


def test_concept_needs_all_its_words_in_order():
    # "experiment design" is shown by A/B testing; a lone "design" is not.
    assert missing("UI design", "A/B testing") == ["ui", "design"]


def test_search_text_adds_the_candidates_own_words():
    vocab = terms.vocabulary(["Python, SQL, Airflow, A/B testing"])
    assert search_text(Requirement("Comfort with experiment design"), vocab) == \
        "Comfort with experiment design (a/b testing)"
    assert search_text(Requirement("Experience with Docker"), vocab) == "Experience with Docker"
