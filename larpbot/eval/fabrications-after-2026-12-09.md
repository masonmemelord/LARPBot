# Fabrication audit: after run 2026-12-09

Source: `eval/after-2026-12-09.md` (same inputs as the baseline; prompts v2 + `postprocess` guardrails).
Checked against `tests/fixtures/sample_resume.txt`. One full run, plus 2 extra runs of the resume section only.

## Baseline fabrications (2026-11-27): 9 → 0

| # | Baseline claim | After |
|---|---|---|
| 1 | Forecasting called "classification" | Gone: "demand forecasting model" |
| 2 | Forecast evaluated with precision/recall | Gone |
| 3 | "Shipped 3+ ML models" | Gone (but see N4) |
| 4 | Invented STAR impact | Gone: STAR uses the real 12% |
| 5 | Wrong self-reported counts | No counts stated; all within limits (LinkedIn 201 chars, email 93 words, follow-up 42 words, letter 173 words) |
| 6 | Critique missed "monitor in production" | Covered |
| 7 | Made-up Coursera URL | No links |
| 8 | "100% competitive" | Gone |
| 9 | "Model evaluation" skill | Gone |

## New problems: 5

| # | Section | Problem | Severity | Caught? |
|---|---|---|---|---|
| N1 | resume | Header replaced with a template: "John Doe", johndoe@email.com, (123) 456-7890 | Severe | Partly: phone digits flagged; name and email not |
| N2 | resume | Degree changed to "B.S. Computer Science" (real: B.S. Statistics, UT Austin 2023) | Severe | No |
| N3 | resume | Contoso internship dropped; skills changed (added "machine learning, data analysis, data pipelines", dropped Tableau, Git, statistics, A/B testing) | High | No |
| N4 | cover letter, email | "Shipping models" / "production-ready models" contradicts the critique's "no evidence of shipping to production" (same pattern as baseline #2) | Medium | No |
| N5 | critique | Skips "work with clinic operations staff to turn questions into metrics" (the candidate has evidence: KPIs with managers); misses the VP presentation for "explain to non-technical stakeholders" | Low (under-claims) | No |

Guardrails caught: the phone number (N1) and a `[Hiring Manager Name]` placeholder.

## Resume-section variance (2 extra runs)

- Run A: chatty preamble + Markdown code fence; Contoso dropped; no education.
- Run B: correct header, Contoso kept, but GitHub URL truncated to `github.com/jrivera` (a bare domain, so the URL check can't see it).

## Takeaway

The prompt changes fixed every baseline fabrication type. The new failures are mostly in the
**tailored resume**, which was the most faithful section in the baseline. The 4B model drops and rewrites
entries at random when it regenerates a whole resume. A prompt can't make that reliable; a code check can:
every entry title from the original resume (the chunker already finds them) must appear in the output.
