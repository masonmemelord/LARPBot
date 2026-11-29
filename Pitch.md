# LARPBot – Make your dreams a little closer

## The Problem
The job market is a difficult place, to say the least. The official unemployment rate sits around 4.1%, close to the national average, but that number doesn't tell the full story. The U.S. government counts someone as unemployed only if they are "at least 16 years old, do not have a job, have actively looked for work in the past 4 weeks, and are currently available to work." That definition leaves out underemployment, people working outside their field, and anyone who has stopped searching.

Ask job seekers how long a search takes and the common answer is 3–6 months, at 6–8 hours a day. Job searching has become a full-time job. Applicants have to get past ATS filters, ghost postings, internal hires, and heavy competition before they ever reach an interview. Much of that time goes to the same tasks over and over: rewriting a resume for each posting, writing cover letters, and drafting messages to recruiters.

## The Solution
LARPBot is an AI career assistant that handles those repeated tasks so you can spend your time on the applications that matter. Tell it your target careers, goals, and companies, and upload your resume. For each job posting, LARPBot builds an **application packet**:

- **A tailored resume** that rewrites your real experience to match the posting. It never makes up skills you don't have.
- **Strengths and gaps:** an honest critique of how well you fit the role and what to improve.
- **A cover letter and answers to common questions** ("Why this company?", "Tell us about a challenge…")
- **Outreach drafts** for LinkedIn, email, or follow-ups with recruiters and connections.

You review everything and click submit. The result is fewer, better applications instead of sending hundreds of generic ones.

## Privacy First
Most AI tools work as a **relay**: your resume goes to the app's server, which forwards it to a third-party AI provider, where it can be logged or kept under someone else's policies.

LARPBot is **self-contained**. The app, the open-source language model, and the retrieval system all run **on your own computer**. Your data never leaves it, and nobody but you ever handles it.

- **Never forwarded:** no OpenAI, Anthropic, or other third-party AI API ever sees your resume, goals, or contacts.
- **Never stored:** your files exist only in memory for your session and are not saved to disk.
- **Works offline:** once the models are downloaded, LARPBot needs no internet connection.
- **Open-source:** anyone can read the code and confirm it does what we say.

## Roadmap
**Phase 1 – Core Skills (MVP)**
Resume tailoring, strengths/gaps critique, cover letters, and outreach drafts, powered by an open-source LLM plus retrieval (RAG) that grounds every output in your real experience. Everything runs locally on your own machine.

**Phase 2 – Web Version, Integrations & Automation (opt-in)**
A hosted web version for people who would rather not install anything. It keeps the same self-contained design: the app, model, and retrieval all run together on our server, with no third-party AI APIs. Files are held in memory only for your session, and a login is required.

Optional connections to email, LinkedIn, and job boards: tracking applications, scheduling follow-ups, and assisted form-filling. These services only ever receive the final application packet you approve, never your raw files, notes, or login credentials.
