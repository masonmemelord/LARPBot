"""Smoke test: every section goes through generate -> clean -> check without
crashing. The LLM is faked, so this runs in milliseconds and needs no Ollama."""

from larpbot import llm
from larpbot.packet import SECTIONS, build_section


def test_every_section_builds(monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda system, user, temperature=0.3: "## Experience\n- Reached 92%.")
    resume = "Jordan Rivera\nAustin, TX\n\nEXPERIENCE\nData Analyst, Northwind (2023)\n- Built it."
    for name in SECTIONS:
        text, found = build_section(name, "Posting", "Goals", [], resume, [], "Jordan Rivera")
        assert isinstance(text, str) and text
        assert any("92" in w for w in found), name  # the invented number is flagged everywhere


def test_model_out_of_room_retries_then_raises(monkeypatch):
    import pytest
    from types import SimpleNamespace
    calls = []
    # What a capped reply really looks like: raw reasoning, no <think> tag at all.
    capped = SimpleNamespace(done_reason="length", message=SimpleNamespace(content="Okay, the user wants"))
    monkeypatch.setattr(llm.ollama, "chat", lambda **kwargs: calls.append(1) or capped)
    with pytest.raises(llm.OutOfRoom):
        llm.chat("system", "user")
    assert len(calls) == 2


def test_retry_succeeds_on_second_try(monkeypatch):
    from types import SimpleNamespace
    replies = iter([
        SimpleNamespace(done_reason="length", message=SimpleNamespace(content="Okay, the user")),
        SimpleNamespace(done_reason="stop", message=SimpleNamespace(content="reasoning</think>\n\n## Answer")),
    ])
    monkeypatch.setattr(llm.ollama, "chat", lambda **kwargs: next(replies))
    assert llm.chat("system", "user") == "## Answer"
