# To do: accuracy and word matching

Open research from the 2026-12-23 work. The numbers, and what was tried and dropped, are in
[eval/after-2026-12-23.md](eval/after-2026-12-23.md). Check any change against the sample:
`uv run python eval/run_sample.py`.

## Word matching

- [ ] **Stop the reworded-skill subagent from accepting loose matches.** In one run it said
  "clinic operations staff" is shown by "Partnered with three regional managers..." (the
  candidate has never worked with clinics), and the critique told them to describe it that
  way. The run before left it as "never mentioned", so the result varies between runs. Ideas: don't
  rescue terms that name a setting or field (clinic, healthcare), require the quote to share a
  word with the term or pass `terms.RELATED`, or ask twice and keep only answers that agree.
  Code: `find_reworded` / `rescue` in `larpbot/critique.py`.
- [ ] **Grow `terms.RELATED` carefully.** It only knows the pairs listed (17 concepts). Collect
  real postings and resumes, note which pairs the critique misses, and add only concrete ones:
  a loose pair ("monitor" <- "dashboard") lets an unmet requirement pass. Every new pair needs
  a test in `tests/test_terms.py` for both the match and a near miss.
- [ ] **Keep generic words out of the notes.** "questions" still shows up as missing or never
  mentioned (see "results", now a stopword). Decide which words like this go in
  `terms.STOPWORDS`, which also affects the keyword-copy guard.

## Retrieval

- [ ] **The embedding model is the bottleneck.** `nomic-embed-text` scores nearly every pair
  0.40-0.65, so it barely separates relevant chunks from the rest. The cloud deployment requirement still never
  retrieves "Deployed as a Gradio app". Compare a stronger model (`mxbai-embed-large`, about
  670 MB; `bge-m3`, about 1.2 GB) on the sample and on a long resume with extra files. Watch speed on
  the Mac.
- [ ] **Give the judge the whole resume when it's short.** The sample resume is about 350
  tokens, and the judge sees 3 of its 8 chunks. Below a size budget, skip retrieval for the
  critique and show everything; keep retrieval for long inputs. Check that the 4B judge doesn't
  pick weaker quotes with more to read.

## Judge stability

- [ ] **The 4B judge flips on borderline requirements.** With the same 3 chunks and the same
  quote, experiment design went partial <-> gap when only the chunk order or the E-numbers
  changed. Evidence is now shown in file order, so retrieval tweaks no longer reshuffle
  verdicts, but borderline ones are still arbitrary. Options: ask twice and combine, or use
  `qwen3.5:9b` for the judge only (measure speed and quality).
- [ ] **The judge's key terms (`asked_for`) varied between two runs of the same input** on the
  CPU machine. Find out whether it's Ollama settings (seed, temperature) or CPU nondeterminism.
