"""Settings. Override any of these with environment variables."""

import os

# Both models run locally through Ollama. Nothing leaves the user's machine.
CHAT_MODEL = os.getenv("LARPBOT_CHAT_MODEL", "qwen3:4b")
EMBED_MODEL = os.getenv("LARPBOT_EMBED_MODEL", "nomic-embed-text")

# How many experience chunks to hand the LLM as evidence per job posting.
TOP_K = int(os.getenv("LARPBOT_TOP_K", "8"))

# Upper bound on chunk size (characters). Your chunker must respect it.
MAX_CHUNK_CHARS = int(os.getenv("LARPBOT_MAX_CHUNK_CHARS", "500"))
