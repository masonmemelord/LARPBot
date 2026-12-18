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

critique:  posting requirements -> per requirement: its own evidence -> judge (JSON)
           -> code checks quotes and key terms -> Strengths / Partial matches / Gaps
writers:   posting (minus unmet lines) + verified matches + evidence -> local LLM
           -> resume / cover letter / outreach
guard:     posting words the candidate never used, claimed as experience -> rewritten or flagged
```

The "Evidence used" tab shows exactly which parts of your experience the
model was given, with similarity scores. Anything you should double-check
(numbers, links, rewritten claims) is listed at the bottom of each tab.

## Tests

```
uv run pytest                                      # fast, no Ollama needed
LARPBOT_E2E=1 uv run pytest tests/test_e2e.py -s   # the real app + models, a few minutes
uv run python eval/run_sample.py                   # print a full packet for the sample resume
```

## Privacy

- The language model and embedding model run in Ollama on your machine.
- The app only listens on 127.0.0.1, so it can't be reached from your network.
- Uploaded files are read into memory, and the app deletes its temporary copy right away.
