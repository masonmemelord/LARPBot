"""LARPBot UI. Run with:  uv run python app.py

Binds to 127.0.0.1 only, so the app is reachable from this machine and
nowhere else.
"""

import os

import gradio as gr

from larpbot import llm
from larpbot.ingest import SUPPORTED, read_file
from larpbot.packet import SECTIONS, build_index, build_section, retrieve_evidence
from larpbot.postprocess import format_warnings


def read_and_discard(path: str | None) -> str:
    """Read an uploaded file, then delete Gradio's temp copy of it."""
    if not path:
        return ""
    try:
        return read_file(path)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def evidence_table(evidence) -> str:
    rows = ["| # | Score | Section | Chunk |", "|---|---|---|---|"]
    for i, (chunk, score) in enumerate(evidence, start=1):
        text = chunk.text.replace("\n", " ").replace("|", "\\|")
        rows.append(f"| E{i} | {score:.3f} | {chunk.section or '-'} | {text} |")
    return "\n".join(rows)


def run(resume_file, extra_files, name, goals, posting):
    outputs = {name: "" for name in SECTIONS}
    status, evidence_md = "", ""

    def snapshot():
        return [status, evidence_md, *outputs.values()]

    problems = llm.check_models()
    if problems:
        status = "**Setup needed:**\n" + "\n".join(f"- {p}" for p in problems)
        yield snapshot()
        return
    if not resume_file or not posting.strip():
        status = "Upload a resume and paste a job posting first."
        yield snapshot()
        return

    resume = read_and_discard(resume_file)
    extras = [read_and_discard(f) for f in (extra_files or [])]

    status = "Indexing your experience..."
    yield snapshot()
    index = build_index([resume, *extras])

    status = "Finding the most relevant evidence..."
    yield snapshot()
    evidence = retrieve_evidence(index, posting)
    evidence_md = evidence_table(evidence)

    flagged = 0
    for section, (title, _prompt, _needs_resume) in SECTIONS.items():
        status = f"Writing: {title}..."
        yield snapshot()
        try:
            text, found = build_section(
                section, posting, goals, evidence, resume, extras, name or ""
            )
        except llm.OutOfRoom as err:
            outputs[section] = f"⚠️ {err}"
            continue
        outputs[section] = text + format_warnings(found)
        flagged += len(found)

    status = "Done. Review everything before you send it."
    if flagged:
        status += f" **⚠️ {flagged} item(s) to check:** see the bottom of each tab."
    yield snapshot()


file_types = sorted(SUPPORTED)

with gr.Blocks(title="LARPBot") as demo:
    gr.Markdown("# LARPBot\nEverything runs on this computer. Nothing is uploaded or saved.")
    with gr.Row():
        with gr.Column(scale=1):
            resume_in = gr.File(label="Your resume", file_types=file_types, type="filepath")
            extras_in = gr.File(
                label="More experience (optional): old resumes, project write-ups, reviews",
                file_types=file_types, file_count="multiple", type="filepath",
            )
            name_in = gr.Textbox(label="Your name (for sign-offs)", lines=1)
            goals_in = gr.Textbox(label="Your goals", lines=3,
                                  placeholder="Target roles, companies, what you want next...")
            posting_in = gr.Textbox(label="Job posting", lines=12,
                                    placeholder="Paste the full job description here")
            go = gr.Button("Build application packet", variant="primary")
        with gr.Column(scale=2):
            status_out = gr.Markdown()
            with gr.Tabs():
                section_outs = []
                for title, _p, _r in SECTIONS.values():
                    with gr.Tab(title):
                        section_outs.append(gr.Markdown())
                with gr.Tab("Evidence used"):
                    evidence_out = gr.Markdown()

    go.click(run, [resume_in, extras_in, name_in, goals_in, posting_in],
             [status_out, evidence_out, *section_outs])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
