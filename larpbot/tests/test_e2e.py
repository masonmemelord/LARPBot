"""End-to-end tests: the app's Build button, start to finish.

* test_app_flow_with_fake_model runs everywhere: the real pipeline and UI
  handler, with Ollama swapped for a fake that plants a copied-keyword claim.
* test_real_app_through_gradio drives the actual Gradio server with the real
  local models. It takes a few minutes, so it only runs when asked:

      LARPBOT_E2E=1 uv run pytest tests/test_e2e.py -s
"""

import os
import re
import shutil
import zlib
from pathlib import Path

import numpy as np
import pytest

import app
from larpbot import llm

FIXTURES = Path(__file__).parent / "fixtures"
SECTION_COUNT = len(app.SECTIONS)


def _fake_embed(texts, kind):
    """Bag-of-words vectors: shared words -> similar vectors. Good enough for retrieval."""
    vectors = np.zeros((len(texts), 256), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            vectors[i, zlib.crc32(word.encode()) % 256] += 1
    return vectors


def _fake_chat_json(system, user, schema, **_):
    props = schema["properties"]
    if "verdict" in props:
        requirement = user.split("REQUIREMENT:\n")[1].split("\n")[0]
        if "Python and SQL" in requirement:
            return {"asked_for": ["Python", "SQL"], "best_evidence_id": "E1", "copied_quote": "Python, SQL, pandas",
                    "missing": "", "verdict": "strength"}
        if "Postgres" in requirement:  # the judge over-claims; code must downgrade it
            return {"asked_for": ["Postgres"], "best_evidence_id": "E1",
                    "copied_quote": "Automated weekly reporting with SQL and Airflow", "missing": "", "verdict": "strength"}
        return {"asked_for": ["Docker"], "best_evidence_id": "", "copied_quote": "", "missing": "", "verdict": "gap"}
    if "actions" in props:
        count = len(re.findall(r"^\d+\. ", user, re.M))
        return {"actions": [{"item": n, "suggested_action": "Build a small project that uses it."}
                            for n in range(1, count + 1)]}
    if "result" in props:
        if "hands-on Postgres experience" in user:
            return {"about": "candidate's past or skills", "phrase": "hands-on Postgres experience", "result": "claim"}
        return {"about": "company or job", "phrase": "", "result": "not a claim"}
    if "rewritten" in props:
        return {"rewritten": ""}
    if "shows_it" in props:
        return {"copied_line": "", "shows_it": "no"}
    if "rewrites" in props:
        return {"rewrites": [{"n": 1, "text": "I automated weekly reporting with SQL and Airflow."}]}
    raise AssertionError(f"unexpected schema {props}")


def _fake_chat(system, user, temperature=0.3, **_):
    if "rewrite resumes" in system:
        return "## Summary\nData analyst.\n\n## Experience\nData Analyst, Northwind Logistics (2023 - Present)\n" \
               "- Automated weekly reporting with SQL and Airflow.\n\n## Projects\nTrailMix - hiking trail recommender\n" \
               "Resume Sentiment Classifier\n\n## Education\nB.S. Statistics, University of Texas at Austin (2023)"
    if "cover letters" in system:
        return "## Cover letter\nDear Hiring Team,\nI have hands-on Postgres experience. " \
               "I'm drawn to your healthcare mission.\nSincerely,\nJordan Rivera"
    return "## LinkedIn connection note\nHi, I'd like to connect.\nJordan Rivera"


@pytest.fixture
def uploaded(tmp_path):
    """Copies of the fixtures, standing in for Gradio's temp uploads (the app deletes them)."""
    resume = tmp_path / "resume.txt"
    shutil.copy(FIXTURES / "sample_resume.txt", resume)
    return resume


def test_app_flow_with_fake_model(monkeypatch, uploaded):
    monkeypatch.setattr(llm, "check_models", lambda: [])
    monkeypatch.setattr(llm, "embed", _fake_embed)
    monkeypatch.setattr(llm, "chat", _fake_chat)
    monkeypatch.setattr(llm, "chat_json", _fake_chat_json)
    posting = (FIXTURES / "sample_job_posting.txt").read_text()

    snapshots = list(app.run(str(uploaded), None, "Jordan Rivera", "Move into ML", posting))
    status, evidence_md, resume, critique_md, letter, outreach = snapshots[-1]

    assert status.startswith("Done.")
    assert not uploaded.exists(), "the app must delete its temp copy of the upload"
    assert evidence_md.startswith("| # | Score |")
    assert all([resume, critique_md, letter, outreach])

    # Critique: code downgraded the over-claimed Postgres strength.
    strengths, partials = critique_md.split("## Partial matches")
    assert "Python and SQL" in strengths and "Postgres" not in strengths
    assert "Never mentioned in your files: Postgres." in partials
    assert "Docker" in critique_md.split("## Gaps")[1].split("## How")[0]

    # Keyword-copy guard: the false Postgres claim is rewritten, the company talk stays.
    assert "hands-on Postgres experience" not in letter
    assert "I automated weekly reporting with SQL and Airflow." in letter
    assert "healthcare mission" in letter
    assert "Rewrote a sentence that claimed **postgres**" in letter

    # The real name/contact header is put back on the resume.
    assert resume.startswith("Jordan Rivera")


def test_missing_inputs_are_explained(monkeypatch):
    monkeypatch.setattr(llm, "check_models", lambda: [])
    status = list(app.run(None, None, "", "", ""))[-1][0]
    assert "Upload a resume" in status


@pytest.mark.skipif(os.getenv("LARPBOT_E2E") != "1", reason="set LARPBOT_E2E=1 to run against real Ollama")
def test_real_app_through_gradio(uploaded):
    problems = llm.check_models()
    if problems:
        pytest.skip("; ".join(problems))
    from gradio_client import Client, handle_file

    app.demo.queue()
    _, url, _ = app.demo.launch(server_name="127.0.0.1", prevent_thread_lock=True, quiet=True)
    try:
        client = Client(url, verbose=False)
        posting = (FIXTURES / "sample_job_posting.txt").read_text()
        result = client.predict(handle_file(str(uploaded)), None, "Jordan Rivera",
                                "Move into ML engineering, ideally healthcare.", posting, api_name="/run")
    finally:
        app.demo.close()

    status, evidence_md, resume, critique_md, letter, outreach = result
    print("\n\n".join(map(str, result)))
    assert status.startswith("Done."), status
    assert "| E1 |" in evidence_md
    for heading in ("## Strengths", "## Partial matches", "## Gaps"):
        assert heading in critique_md
    assert resume.startswith("Jordan Rivera")
    assert "Dear Hiring Team" in letter
    assert "LinkedIn" in outreach
    for text in (resume, critique_md, letter, outreach):
        assert "⚠️ The model" not in text, text  # no section ran out of room
