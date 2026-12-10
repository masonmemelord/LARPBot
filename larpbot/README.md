# LARPBot

A local-first AI career assistant. Upload your resume, paste a job posting, and
get a tailored resume, an honest strengths/gaps critique, a cover letter, and
outreach drafts. Everything runs on your own computer.

## Setup

1. Install [Ollama](https://ollama.com/download) and open it.
2. Download the two models (about 3 GB total):
   ```
   ollama pull qwen3:4b-instruct
   ollama pull nomic-embed-text
   ```
3. Install [uv](https://docs.astral.sh/uv/), then from this folder:
   ```
   uv run python app.py
   ```
4. Open http://127.0.0.1:7860

## How it works

```
resume + extra docs -> chunk -> embed -> in-memory vector index
job posting -> embed -> nearest chunks = "evidence"
evidence + posting + goals -> local LLM -> application packet
```

The "Evidence used" tab shows exactly which parts of your experience the
model was given, with similarity scores.

## Privacy

- The language model and embedding model run in Ollama on your machine.
- The app only listens on 127.0.0.1, so it can't be reached from your network.
- Uploaded files are read into memory, and the app deletes its temporary copy right away.
