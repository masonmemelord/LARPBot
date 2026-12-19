from larpbot import tailor

RESUME = """## Experience
**Analyst, Acme** (2023)
- Wrote reports.
- Built a model.

**Intern, Beta** (2022)
- Cleaned data.

## Projects
**One**
- Wrote a parser.

**Two**
- Shipped an app."""

SCORES = {"- Wrote reports.": .1, "- Built a model.": .9, "- Cleaned data.": 1.0,
          "- Wrote a parser.": .2, "- Shipped an app.": .8}


def test_bullets_move_within_a_job_but_never_between_jobs(monkeypatch):
    monkeypatch.setattr(tailor, "match_bullets", lambda *a: (SCORES, {}))
    monkeypatch.setattr(tailor, "write_summary", lambda *a: "")
    out = tailor.tailor(RESUME, RESUME, "Engineer", "", ["x"])[0]
    order = ["Acme", "Built a model", "Wrote reports", "Beta", "Cleaned data", "Two", "Shipped", "One", "parser"]
    assert [out.index(x) for x in order] == sorted(out.index(x) for x in order)
    assert sorted(l for l in out.splitlines() if l) == sorted(l for l in RESUME.splitlines() if l)


def test_continuation_lines_stay_with_their_bullet():
    lines = ["- Low", "  more low", "- High"]
    assert tailor.sort_bullets(lines, {"- Low": .1, "- High": .9}) == ["- High", "- Low", "  more low"]


def test_posting_skills_come_first_and_none_are_added():
    vocab = {"git", "python", "qt"}
    assert tailor.sort_skills(["**Tools:** SQL, Git, Python"], vocab) == ["**Tools:** Git, Python, SQL"]
    assert tailor.sort_skills(["AWS (S3, EC2), Git"], vocab) == ["AWS (S3, EC2), Git"]


def test_summary_is_added_only_when_grounded(monkeypatch):
    monkeypatch.setattr(tailor, "match_bullets", lambda *a: (SCORES, {}))
    monkeypatch.setattr(tailor.llm, "chat", lambda *a, **k: "Analyst who built a model at Acme.")
    assert tailor.tailor(RESUME, RESUME, "Engineer", "", ["x"])[0].startswith("## Summary\nAnalyst who built")
    monkeypatch.setattr(tailor.llm, "chat", lambda *a, **k: "Seasoned Kubernetes architect, 99% uptime.")
    assert "Kubernetes" not in tailor.tailor(RESUME, RESUME, "Engineer", "", ["x"])[0]


def test_own_summary_wins_over_a_generated_one(monkeypatch):
    monkeypatch.setattr(tailor, "match_bullets", lambda *a: (SCORES, {}))
    monkeypatch.setattr(tailor, "write_summary", lambda *a: "Generated.")
    out = tailor.tailor(RESUME, "SUMMARY\nMy own words.\n\nEXPERIENCE\n- Built a model.", "Engineer", "", ["x"])[0]
    assert out.startswith("## Summary\nMy own words.") and "Generated" not in out


def test_summary_never_states_durations():
    assert not tailor.summary_is_grounded("Analyst with three years building models.", "three years analyst building models", "", "")


OLD = "Built a forecasting model in Python (scikit-learn) that cut overstock by 12%."


def test_safe_edits_reorder_the_same_facts():
    assert tailor.edit_is_safe(OLD, "Cut overstock by 12% by building a forecasting model in Python (scikit-learn).")


def test_unsafe_edits_are_rejected():
    for bad in (
        OLD,  # no change
        "Cut overstock by 15% by building a forecasting model in Python (scikit-learn).",
        "Cut overstock by 12% by building a forecasting model in Python.",
        "Cut overstock by 12% by building a real-time forecasting model in Python (scikit-learn).",
        "Led a team that cut overstock by 12% with a forecasting model in Python (scikit-learn).",
    ):
        assert not tailor.edit_is_safe(OLD, bad), bad


def test_edits_are_applied_and_reported(monkeypatch):
    good = "Cut overstock by 12% by building a forecasting model in Python (scikit-learn)."
    monkeypatch.setattr(tailor.llm, "chat_json", lambda *a, **k: {"rewritten": good})
    text, notes = tailor.edit_bullets("- " + OLD, {"- " + OLD: 1.0}, {"- " + OLD: "Build models"})
    assert text == "- " + good and len(notes) == 1 and OLD in notes[0]
    monkeypatch.setattr(tailor.llm, "chat_json", lambda *a, **k: {"rewritten": "Expert in Kubernetes."})
    assert tailor.edit_bullets("- " + OLD, {"- " + OLD: 1.0}, {"- " + OLD: "x"}) == ("- " + OLD, [])
