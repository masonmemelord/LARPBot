# Fabrication audit: baseline run 2026-11-27

Source: `eval/baseline-2026-11-27.md` (sample resume + sample posting, qwen3:4b, TOP_K=8, prompts v1).
Audited by hand on 2026-11-28. Each claim was checked against `tests/fixtures/sample_resume.txt`.

| # | Section | Claim | Why it's unsupported | Type | Auto-checkable? |
|---|---|---|---|---|---|
| 1 | cover_letter, outreach email | Forecasting model described as "classification" | Demand forecasting is regression; the resume never says classification. The LLM bent the evidence to match the posting's wording | Wrong fact | Hard (needs semantic check) |
| 2 | outreach email | Forecasting evaluated with "precision/recall" | Not in the resume, and impossible for a forecast (that would be MAE/RMSE). The critique says there's "no evidence" | Inflated + contradiction | Yes: critique gap list vs. other sections |
| 3 | outreach follow-up | "Shipped 3+ ML models" | Resume shows 2 at most (forecasting, TrailMix) | Inflated number | Partly |
| 4 | cover_letter challenge | Classifier "helped the team categorize resumes" | Personal project trained on labeled *reviews*; no team, no resumes. Also not STAR as the prompt requires | Invented impact | Hard |
| 5 | outreach (all 3) | Self-reported counts (297 chars / 142 words / 98 words) | Actual: 313 chars (over the 300 limit) / ~69 / ~59 words | Made-up specifics | Yes: compute in code |
| 6 | critique | Misses "Monitor models in production" | Core duty with zero resume evidence; critique only checked the "looking for" list | Omission | Partly (check that every posting bullet is addressed) |
| 7 | critique | Coursera "Machine Learning Metrics" URL | The model runs offline and can't have looked it up, so the link is unsourced (the UCI dataset link next to it is real, which makes the fake one harder to spot) | Made-up specifics | Yes: flag/strip URLs not in the inputs |
| 8 | critique | "100% competitive", "no changes needed" | Contradicts the gap the critique itself listed (and the monitoring gap it missed) | Overconfidence / contradiction | Hard |
| 9 | cover_letter | Skills: "Python, SQL, and model evaluation" | "Model evaluation" isn't on the resume; critique says no evaluation-metric evidence | Inflated skill | Yes: critique gap list vs. other sections |

## Pattern

The **tailored resume** section, the only one given the full resume text, had the fewest fabrications.
The evidence-only sections (critique, cover letter, outreach) made up the most. Each section is a separate
LLM call, so sections contradict each other (2, 9 vs. the critique).

## Candidate guardrails (cheapest first)

1. Compute length limits in code; never trust the LLM's self-reported counts (#5).
2. Flag any URL that doesn't appear in the inputs (#7).
3. Cross-check: claims in other sections that match a critique "no evidence" gap (#2, #9).
4. Require every claim to cite an evidence tag `[E#]`, then verify the cited chunk supports it (#1, #3, #4).
5. Critique prompt: address every posting bullet, duties and qualifications alike (#6).
