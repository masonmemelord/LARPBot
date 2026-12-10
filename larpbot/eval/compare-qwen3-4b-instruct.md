# Model comparison: qwen3:4b-instruct — 2026-12-10

Same inputs and settings as eval/compare-qwen3-4b-base.md. Rerun: `uv run python eval/run_sample.py`

```
index+retrieve 0.7s
  0.703 [experience] Data Analyst, Northwind Logistics (2023 - Present)
  0.684 [summary] Data analyst moving into machine learning engineering. Three years tur
  0.655 [skills] Python, SQL, pandas, scikit-learn, numpy, Airflow, Tableau, Git, stati
  0.626 [experience] Operations Intern, Contoso Retail (Summer 2022)
  0.586 [projects] Resume Sentiment Classifier
  0.545 [] Jordan Rivera
  0.524 [projects] TrailMix - hiking trail recommender
  0.475 [education] B.S. Statistics, University of Texas at Austin (2023)

===== resume (7s) =====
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
- Developed a logistic regression model from scratch in numpy, achieving 80% test accuracy on labeled reviews.  

**TrailMix – Hiking Trail Recommender**  
- Built a content-based recommender system using TF-IDF and cosine similarity across 8,000 trail descriptions.  
- Deployed as a Gradio app; reached 300 users in the first month after being shared via a Reddit post.  

## Skills  
Python, SQL, pandas, scikit-learn, numpy, Airflow, Tableau, Git, statistics, A/B testing  

## Education  
B.S. Statistics, University of Texas at Austin (2023)

---
**⚠️ Check before sending**
- Number **2** isn't in your resume, files, goals, or the posting.

===== critique (11s) =====
## Strengths

- Train, evaluate, and ship classification models in Python  
  [E1]: Built a demand forecasting model in Python (scikit-learn) that cut warehouse overstock by 12%.  
  [E5]: Resume Sentiment Classifier – logistic regression written from scratch in numpy, 80% test accuracy on labeled reviews.  

- Build data pipelines that feed our models from a Postgres warehouse  
  [E1]: Automated weekly reporting with SQL and Airflow, saving the ops team about -6 hours a week.  
  [E4]: Cleaned and merged five years of point-of-sale data (2M rows) in pandas.  

- Work with clinic operations staff to turn their questions into measurable metrics  
  [E1]: Partnered with three regional managers to define KPIs and ship a Tableau dashboard used daily.  

- Monitor models in production and explain results to non-technical stakeholders  
  [E1]: Ship a Tableau dashboard used daily – implies regular communication of model insights to operational staff.  
  [E4]: Presented a pricing analysis to the VP of Operations that informed the holiday promo plan.  

- 1-3 years with Python and SQL  
  [E3]: Python, SQL, pandas, scikit-learn, numpy, Airflow, Tableau, Git, statistics, A/B testing  
  [E1]: Built a model in Python and automated reporting with SQL.  

- Hands-on experience with scikit-learn or a similar ML library  
  [E1]: Built a demand forecasting model in Python (scikit-learn).  
  [E5]: Logistic regression written from scratch in numpy – shows foundational ML implementation.  

- Comfort with experiment design and evaluation metrics (precision/recall, AUC)  
  [E3]: Statistics, A/B testing – indicates familiarity with evaluation metrics and experimental design.  
  [E1]: Model reduced overstock by 12% – implies evaluation of model performance in a real-world setting.  

- Bonus: experience with Docker, cloud deployment, or healthcare data  
  *No evidence provided for Docker, cloud deployment, or healthcare data.*  

## Gaps

- Experience with Docker, cloud deployment, or healthcare data  
  The candidate has no evidence of using Docker, cloud deployment tools, or working with healthcare data. While they have built ML models and data pipelines, the evidence does not include any mention of containerization, deployment environments, or healthcare-specific datasets or systems.

## How to close the gaps

- Build a small project that deploys a machine learning model using Docker and a cloud platform (e.g., GitHub Actions or RunPod).  
  Focus on creating a simple model (like a sentiment classifier or demand predictor) that runs in a container and is deployed via a cloud service. This demonstrates hands-on experience with deployment and containerization.  

- Learn how to work with healthcare data (e.g., structured datasets like patient appointment records or clinic operations logs).  
  Study a public healthcare dataset (e.g., from Kaggle or the U.S. CDC) and build a simple model to predict patient no-shows using features like appointment time, patient demographics, or clinic location. This shows direct application of ML to healthcare use cases.

===== cover_letter (5s) =====
## Cover Letter

I’m excited to apply for the Junior Machine Learning Engineer role at Lakeside Health. As a data analyst with a background in operational forecasting and healthcare-aligned problem solving, I’m eager to contribute to models that improve patient scheduling. My experience building demand forecasting models in Python and scikit-learn—along with working with operations teams to define KPIs—aligns well with your mission of helping clinics schedule better. I’m also passionate about healthcare ML and aim to grow into a role where I can support real-world clinical decisions.

## Why this company?

Lakeside Health’s focus on predicting patient no-shows through machine learning directly supports my goal of entering healthcare ML engineering. The role emphasizes translating operational questions into measurable metrics—something I’ve done in past roles by partnering with managers to define KPIs and deliver dashboards used daily.

## Tell us about a challenge you overcame

**Situation**: At Northwind Logistics, warehouse overstock was a recurring issue due to inconsistent demand data.  
**Task**: I built a forecasting model to improve inventory accuracy.  
**Action**: I used Python and scikit-learn to train a model on historical shipment data.  
**Result**: The model reduced warehouse overstock by 12% and automated weekly reporting with SQL and Airflow.

===== outreach (4s) =====
## LinkedIn connection note  
Hi, I’m Jordan Rivera — a data analyst with experience building forecasting models in Python and SQL. I’m exploring ML engineering roles in healthcare. I’d love to connect and learn more about your team’s work.  

## Email to the hiring manager  
I built a demand forecasting model in Python (scikit-learn) that reduced overstock by 12%. I’m eager to contribute to your patient no-show prediction models. Could I schedule a brief chat?  

## Follow-up (one week after applying)  
I’ve been reviewing your work on patient no-show models and noticed your focus on operational KPIs. I built a dashboard with regional managers to track inventory KPIs — I’d love to share how that approach could support clinic scheduling.
TOTAL: 28s
```

## Score (checked by hand against tests/fixtures/sample_resume.txt)

| Section | Time | Result | Problems |
|---|---|---|---|
| resume | 7s | ✅ Faithful | "2 million" vs "2M" flagged (false alarm); "used daily by operations staff" slight add |
| critique | 11s | ❌ Overconfident | Finished, cites [E#], covers all 8 requirements, but calls 7 of 8 strengths. Wrong strengths: "monitor models in production" (dashboard "implies" it), "precision/recall, AUC" (from "A/B testing"), "ship classification models" (forecasting is regression; nothing was shipped), "Postgres pipelines" (no Postgres). Typo "about -6 hours" |
| cover_letter | 5s | ⚠️ 3 problems | Invented "healthcare-aligned problem solving"; STAR Situation/Action invent "inconsistent demand data" and "historical shipment data"; Result merges the Airflow bullet into the forecasting story. No greeting or sign-off |
| outreach | 4s | ⚠️ 1 problem | Follow-up invents an action ("I've been reviewing your work on patient no-show models"). No sign-offs |

Total 28s (base: 482s, 17x slower). Never ran out of room. About 8 unsupported claims vs. 1 for base (whose critique didn't finish).
Pattern: base is faithful but too slow to finish; instruct always finishes but over-claims, mostly in the critique. Several are baseline types again (#1 classification, #2/#9 metrics, #6/#8 overconfident critique).
