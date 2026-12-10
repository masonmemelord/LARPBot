# Model comparison: qwen3:4b (base) — 2026-12-10

Sample resume + sample posting, TOP_K=8, all guardrails, NUM_CTX=8192, MAX_TOKENS=6000, 1 retry. Rerun: `uv run python eval/run_sample.py`

```
index+retrieve 0.6s
  0.703 [experience] Data Analyst, Northwind Logistics (2023 - Present)
  0.684 [summary] Data analyst moving into machine learning engineering. Three years tur
  0.655 [skills] Python, SQL, pandas, scikit-learn, numpy, Airflow, Tableau, Git, stati
  0.626 [experience] Operations Intern, Contoso Retail (Summer 2022)
  0.586 [projects] Resume Sentiment Classifier
  0.545 [] Jordan Rivera
  0.524 [projects] TrailMix - hiking trail recommender
  0.475 [education] B.S. Statistics, University of Texas at Austin (2023)

===== resume (72s) =====
Jordan Rivera  
Austin, TX | jordan.rivera@example.com | github.com/jrivera-example

## Summary
Data analyst moving into machine learning engineering. Three years turning messy operational data into dashboards and forecasts that teams actually use.

## Experience
Data Analyst, Northwind Logistics (2023 - Present)
- Built a demand forecasting model in Python (scikit-learn) that cut warehouse overstock by 12%.
- Automated weekly reporting with SQL and Airflow, saving the ops team about 6 hours a week.
- Partnered with three regional managers to define KPIs and ship a Tableau dashboard used daily.

Operations Intern, Contoso Retail (Summer 2022)
- Cleaned and merged five years of point-of-sale data (2M rows) in pandas.
- Presented a pricing analysis to the VP of Operations that informed the holiday promo plan.

## Projects
Resume Sentiment Classifier
- Logistic regression written from scratch in numpy, 80% test accuracy on labeled reviews.

TrailMix - hiking trail recommender
- Content-based recommender using TF-IDF and cosine similarity over 8,000 trail descriptions.
- Deployed as a Gradio app; 300 users in the first month from a Reddit post.

## Education
B.S. Statistics, University of Texas at Austin (2023)

## Skills
Python, SQL, pandas, scikit-learn, numpy, Airflow, Tableau, Git, statistics, A/B testing

===== critique (202s) =====
OUT OF ROOM: The model ran out of room before it finished. Click Build again.

===== cover_letter (57s) =====
## Cover letter
Hi,

I’m excited to apply for the Junior Machine Learning Engineer role at Lakeside Health. My experience building and deploying classification models—like a sentiment classifier with 80% test accuracy using logistic regression from scratch in numpy—directly aligns with your need for hands-on Python and scikit-learn skills. Additionally, I automated weekly reporting with SQL and Airflow at Northwind Logistics, saving the operations team about 6 hours per week, and partnered with regional managers to define KPIs for a Tableau dashboard used daily—addressing your requirement to work with operations staff to turn questions into metrics.

With a B.S. in Statistics and strong foundational skills in Python, SQL, and machine learning, I’m eager to contribute to your team’s mission of improving clinic scheduling through patient no-show prediction. My goal is to move into ML engineering in healthcare, and Lakeside Health’s work is a perfect fit.

Jordan Rivera

## Why this company?
Lakeside Health’s mission to predict patient no-shows and improve clinic scheduling aligns with my goal to move into ML engineering in healthcare. My experience building classification models and collaborating with operations teams to define KPIs demonstrates I can contribute to your patient no-show prediction work. I’m passionate about healthcare data and have a strong foundation in statistics and Python, which I can leverage to help your team ship models with real-world impact.

## Tell us about a challenge you overcame
Situation: At Northwind Logistics, the operations team spent significant time manually generating weekly reports.  
Task: I aimed to automate this process to save time and provide actionable metrics.  
Action: I built a data pipeline using SQL and Airflow and created a Tableau dashboard.  
Result: The automation saved the operations team about 6 hours per week and the dashboard was used daily by regional managers to define KPIs.

===== outreach (150s) =====
## LinkedIn connection note
Hi, I built a scikit-learn model that cut warehouse overstock by 12%. Moving into ML engineering — would love to discuss how forecasting skills could help clinics schedule better.

## Email to the hiring manager
Dear Hiring Team,

I built a scikit-learn demand forecasting model that reduced warehouse overstock by 12% at Northwind Logistics. I'm now transitioning into ML engineering and would appreciate the chance to discuss how this experience could support your team's scheduling improvements.

Best regards,  
Jordan Rivera

## Follow-up (one week after applying)
Hi Hiring Team,  

Following up on my application, I automated weekly reporting with SQL and Airflow at Northwind Logistics, saving about 6 hours per week for the ops team. I’m excited to see how this operational efficiency could support scheduling improvements.  

Best,  
Jordan Rivera
TOTAL: 482s
```

## Score (checked by hand against tests/fixtures/sample_resume.txt)

| Section | Time | Result | Problems |
|---|---|---|---|
| resume | 72s | ✅ Faithful | None: every entry, real header, real degree, 0 warnings |
| critique | 202s | ❌ OUT OF ROOM | Hit the 6000-token cap on both tries (also failed in v3: 2 of 2 runs) |
| cover_letter | 57s | ⚠️ Mostly faithful | "building and **deploying** classification models" (the classifier was never deployed; TrailMix was); STAR Result merges the KPI and dashboard bullets |
| outreach | 150s | ✅ Faithful | None; greeting and sign-off correct, no self-reported counts |

Total 482s (~8 min), 202s of it spent on the failed critique. Guardrail warnings: 0 (the one inflation is semantic, so no code check catches it).
Baseline fabrication types (11-27 audit): 0 of 9 recurred.
