"""Settings. Override any of these with environment variables."""

import os

# Both models run locally through Ollama. Nothing leaves the user's machine.
CHAT_MODEL = os.getenv("LARPBOT_CHAT_MODEL", "qwen3:4b-instruct")
EMBED_MODEL = os.getenv("LARPBOT_EMBED_MODEL", "nomic-embed-text")

# How many experience chunks to hand the LLM as evidence per job posting.
TOP_K = int(os.getenv("LARPBOT_TOP_K", "8"))

# Base qwen3:4b wrote hidden reasoning before every answer (it ignored think=False),
# so long sections ran out of room and the critique never finished (eval/
# compare-qwen3-4b-base.md). We switched to the non-reasoning instruct model on
# 2026-12-10; the bigger window + hard cap stay as a safety net.
NUM_CTX = int(os.getenv("LARPBOT_NUM_CTX", "8192"))
MAX_TOKENS = int(os.getenv("LARPBOT_MAX_TOKENS", "6000"))

# Upper bound on chunk size (characters). Your chunker must respect it.
MAX_CHUNK_CHARS = int(os.getenv("LARPBOT_MAX_CHUNK_CHARS", "500"))
