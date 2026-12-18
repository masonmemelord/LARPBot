"""Thin wrapper around the local Ollama server (http://localhost:11434).

Two jobs:
  * chat()  - ask the local LLM to write something
  * embed() - turn texts into vectors for retrieval
"""

import json

import numpy as np
import ollama

from .config import CHAT_MODEL, EMBED_MODEL, MAX_TOKENS, NUM_CTX


def chat(system: str, user: str, temperature: float = 0.3, attempts: int = 2) -> str:
    """Ask the local LLM. Retries once if it runs out of room: how long qwen3
    reasons varies a lot from run to run, so a second try usually fits."""
    for _ in range(attempts):
        response = ollama.chat(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            options={"temperature": temperature, "num_ctx": NUM_CTX, "num_predict": MAX_TOKENS},
            think=False,  # qwen3 "thinking" mode is slow on laptops; off for now
        )
        # Hit MAX_TOKENS: either still reasoning (no answer at all) or the answer
        # was cut off. Ollama's template opens the <think> tag itself, so a cut-off
        # reply has no tag in it: done_reason is the only reliable signal.
        if getattr(response, "done_reason", None) == "length":
            continue
        text = response.message.content
        # Older qwen3 downloads ignore think=False and put their reasoning in the
        # reply anyway. Keep only what comes after the closing tag.
        if "</think>" in text:
            text = text.split("</think>", 1)[1]
        return text.strip()
    raise OutOfRoom("The model ran out of room before it finished. Click Build again.")


class OutOfRoom(RuntimeError):
    """The model used its whole token budget before writing an answer."""


def chat_json(system: str, user: str, schema: dict, attempts: int = 2) -> dict:
    """Ask the local LLM for JSON that matches `schema` (a JSON Schema).

    Ollama constrains decoding to the schema, so the reply always parses as long
    as it finished. Used by the small "subagent" calls (parse the posting, judge
    one requirement, check one sentence), where free text would need fragile
    parsing. Ollama generates properties in ALPHABETICAL order, not schema
    order, so name them so the fields the model should think through (quote,
    what's missing) sort before the decision (verdict).
    """
    for _ in range(attempts):
        response = ollama.chat(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            format=schema,
            options={"temperature": 0, "num_ctx": NUM_CTX, "num_predict": 1500},
            think=False,
        )
        if getattr(response, "done_reason", None) == "length":
            continue
        try:
            return json.loads(response.message.content)
        except json.JSONDecodeError:
            continue
    raise OutOfRoom("The model couldn't finish a step. Click Build again.")


def embed(texts: list[str], kind: str) -> np.ndarray:
    """Embed a batch of texts. Returns an array of shape (len(texts), dim).

    `kind` is "document" (things we store) or "query" (things we search with).
    nomic-embed-text was trained with these task prefixes, and retrieval
    quality drops noticeably if you leave them off.
    """
    if kind not in {"document", "query"}:
        raise ValueError("kind must be 'document' or 'query'")
    prefix = "search_document: " if kind == "document" else "search_query: "
    response = ollama.embed(model=EMBED_MODEL, input=[prefix + t for t in texts])
    return np.asarray(response.embeddings, dtype=np.float32)


def check_models() -> list[str]:
    """Return a list of problems (empty if Ollama and both models are ready)."""
    try:
        installed = {m.model for m in ollama.list().models}
    except Exception:
        return ["Ollama isn't running. Start the Ollama app (or run `ollama serve`)."]
    problems = []
    for name in (CHAT_MODEL, EMBED_MODEL):
        tagged = name if ":" in name else f"{name}:latest"
        if tagged not in installed:
            problems.append(f"Model {name!r} not installed. Run: ollama pull {name}")
    return problems
