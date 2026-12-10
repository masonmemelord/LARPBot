# qwen3:4b-instruct with tightened prompts — 2026-12-10

Same inputs as eval/compare-qwen3-4b-instruct.md. Rerun: `uv run python eval/run_sample.py`

```
index+retrieve 0.1s
  0.703 [experience] Data Analyst, Northwind Logistics (2023 - Present)
  0.684 [summary] Data analyst moving into machine learning engineering. Three years tur
  0.655 [skills] Python, SQL, pandas, scikit-learn, numpy, Airflow, Tableau, Git, stati
  0.626 [experience] Operations Intern, Contoso Retail (Summer 2022)
  0.586 [projects] Resume Sentiment Classifier
  0.545 [] Jordan Rivera
  0.524 [projects] TrailMix - hiking trail recommender
  0.475 [education] B.S. Statistics, University of Texas at Austin (2023)

===== resume (5s) =====
Jordan Rivera  
Austin, TX | jordan.rivera@example.com | github.com/jrivera-example

## Summary  
Data analyst moving into machine learning engineering. Three years turning messy operational data into dashboards and forecasts that teams actually use.

## Experience  
**Data Analyst, Northwind Logistics** (2023 – Present)  
- Built a demand forecasting model in Python using scikit-learn that reduced warehouse overstock by 12%.  
- Automated weekly reporting with SQL and Airflow, saving the operations team approximately 6 hours per week.  
- Collaborated with three regional managers to define key performance indicators and delivered a Tableau dashboard used daily by operations staff.  

**Operations Intern, Contoso Retail** (Summer 2022)  
- Cleaned and merged five years of point-of-sale data (2 million rows) using pandas.  
- Presented a pricing analysis to the VP of Operations that influenced the holiday promotion strategy.  

## Projects  
**Resume Sentiment Classifier**  
- Developed a logistic regression model from scratch using numpy, achieving 80% test accuracy on labeled reviews.  

**TrailMix – Hiking Trail Recommender**  
- Built a content-based recommender system using TF-IDF and cosine similarity across 8,000 trail descriptions.  
- Deployed as a Gradio app; reached 300 users in the first month after being shared on Reddit.  

## Skills  
Python, SQL, pandas, scikit-learn, numpy, Airflow, Tableau, Git, statistics, A/B testing  

## Education  
B.S. Statistics, University of Texas at Austin (2023)

---
**⚠️ Check before sending**
- Number **2** isn't in your resume, files, goals, or the posting.

===== critique (9s) =====
## Strengths  
- Train, evaluate, and ship classification models in Python: [E1] "Built a demand forecasting model in Python (scikit-learn)" and [E5] "Resume Sentiment Classifier - Logistic regression written from scratch in numpy" directly show hands-on classification model development in Python.  
- Build data pipelines that feed our models from a Postgres warehouse: [E1] "Automated weekly reporting with SQL and Airflow" shows experience with SQL and workflow automation; Airflow is a data pipeline tool. While Postgres is not explicitly mentioned, the use of SQL and Airflow implies pipeline work with structured data.  
- Work with clinic operations staff to turn their questions into measurable metrics: [E1] "Partnered with three regional managers to define KPIs" demonstrates collaboration with operational staff to establish measurable outcomes.  
- Monitor models in production and explain results to non-technical stakeholders: [E1] "Ship a Tableau dashboard used daily" shows delivery of a visual tool used by staff; [E2] "Data analyst moving into machine learning engineering" indicates intent to transition into ML engineering with stakeholder-facing deliverables.  

## Partial matches  
- Hands-on experience with scikit-learn or a similar ML library: [E1] and [E3] confirm use of scikit-learn in a demand forecasting model.  
- Comfort with experiment design and evaluation metrics (precision/recall, AUC): [E3] lists "A/B testing" and "statistics", which are related to evaluation metrics. However, no evidence shows direct use of precision, recall, or AUC in model evaluation. The sentiment classifier uses accuracy, not precision/recall/AUC.  
- Bonus: experience with Docker, cloud deployment, or healthcare data: No evidence mentions Docker, cloud deployment, or healthcare data. The TrailMix project is in hiking, not healthcare.  

## Gaps  
- No evidence of experience with Postgres specifically.  
- No evidence of model monitoring in production.  
- No evidence of experience in healthcare data or healthcare domain.  

## How to close the gaps  
- Learn how to work with PostgreSQL databases by practicing queries on public datasets and building small ETL scripts to extract, clean, and structure data from a Postgres source.  
- Study model monitoring tools (e.g., metrics tracking, drift detection) and practice building a simple monitoring script using Python and logging to track model performance over time.  
- Research healthcare data use cases and build a small project (e.g., patient appointment data simulation) to demonstrate understanding of healthcare data patterns and ethical considerations, even if not using real data.

===== cover_letter (5s) =====
## Cover Letter

Dear Hiring Team,

I’m excited about the opportunity to contribute to your ML team building models that help clinics reduce patient no-shows. As a data analyst moving into ML engineering, I’ve built forecasting models and data pipelines in Python and SQL—skills directly aligned with your needs. I’ve also worked with operations staff to define KPIs and deliver dashboards used daily, which supports your goal of turning questions into measurable outcomes.

I’m especially interested in healthcare ML because I want to apply my technical skills to improve real-world patient experiences.

## Why this company?

You’re building predictive models to improve clinic scheduling—something I’ve worked on through demand forecasting and operational analytics. Your focus on translating model results to non-technical staff aligns with my experience designing dashboards used daily. The use of Python and SQL in data pipelines matches my hands-on experience. I’m drawn to healthcare applications because I want to grow in this domain.

## Tell us about a challenge you overcame

**Situation:** At Northwind Logistics, warehouse overstock was a recurring issue.  
**Task:** Build a demand forecasting model to reduce excess inventory.  
**Action:** Used Python with scikit-learn to train a model on historical shipment data.  
**Result:** Cut warehouse overstock by 12%.

===== outreach (3s) =====
## LinkedIn connection note  
Hi, I’m Jordan Rivera — a data analyst moving into ML engineering. I built a demand forecasting model in Python (scikit-learn) that reduced overstock by 12%. I’d love to connect and learn more about your work in healthcare ML.  

Jordan Rivera  

## Email to the hiring manager  
Hi, I’m Jordan Rivera — I built a demand forecasting model in Python (scikit-learn) that cut warehouse overstock by 12%. I’m excited about your work in patient no-show prediction and would love to contribute to a team that turns operational data into real impact.  

Best,  
Jordan Rivera  

## Follow-up (one week after applying)  
Hi, I hope you’re well. I recently built a resume sentiment classifier using logistic regression from scratch in numpy, achieving 80% test accuracy on labeled reviews. I’d love to learn more about how your team translates operational questions into measurable metrics.  

Best,  
Jordan Rivera
TOTAL: 22s
```

## Score (this run + 3 earlier runs of each section, checked by hand)

| Section | Before tightening | After tightening |
|---|---|---|
| resume | ✅ Faithful | ✅ Faithful (unchanged) |
| critique | 7/8 called strengths, 4 wrong | ❌ Still overconfident and now **self-contradictory**: "Postgres" and "monitoring" listed as strengths *and* as gaps; strengths written with hedges ("not explicitly mentioned... implies"); forecasting still counted as classification |
| cover_letter | 3 problems | ✅ Mostly fixed across 3 runs: no "deployed", no precision/recall, no healthcare background. Left: STAR adds "historical shipment/sales data"; the sign-off is sometimes missing |
| outreach | 1 problem | ✅ Fixed across 4 runs: greeting, sign-off, new fact in the follow-up. Minor: "recently built" |

Lesson: naming forbidden words in the prompt ("never say deployed / precision") made the 4B model *more* likely to use them (2 of 3 runs claimed precision/recall/AUC). Removed.
Critique: prompt rules alone don't fix it; it needs a structural change (see proposal).
