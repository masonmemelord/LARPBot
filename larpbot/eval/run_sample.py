"""Run the whole pipeline on the sample resume + posting and print the packet.

    uv run python eval/run_sample.py            # the default model
    LARPBOT_CHAT_MODEL=qwen3.5:9b uv run python eval/run_sample.py
"""
import sys
import time

sys.path.insert(0, ".")  # run from the larpbot/ folder
from larpbot.config import CHAT_MODEL
from larpbot.ingest import read_file
from larpbot.packet import build_packet
from larpbot.postprocess import format_warnings

resume = read_file("tests/fixtures/sample_resume.txt")
posting = read_file("tests/fixtures/sample_job_posting.txt")
goals = "Move into ML engineering, ideally healthcare."

print(f"model: {CHAT_MODEL}")
start = last = time.time()
for event in build_packet(resume, [], posting, goals, "Jordan Rivera"):
    if event[0] == "status":
        print(f"  ... {event[1]}", flush=True)
    elif event[0] == "evidence":
        print(f"evidence ({time.time() - last:.1f}s)")
        for i, (c, s) in enumerate(event[1], start=1):
            print(f"  E{i} {s:.3f} [{c.section}] {c.text.splitlines()[0][:70]}")
    else:
        _kind, name, text, found = event
        print(f"\n===== {name} ({time.time() - last:.0f}s) =====\n{text}{format_warnings(found)}", flush=True)
    if event[0] != "status":
        last = time.time()
print(f"\nTOTAL: {time.time() - start:.0f}s")
