import sys, time
sys.path.insert(0, ".")  # run from MVP-Sprint/larpbot: uv run python eval/run_sample.py
from larpbot.ingest import read_file
from larpbot.packet import SECTIONS, build_index, retrieve_evidence, generate_section
resume = read_file("tests/fixtures/sample_resume.txt")
posting = read_file("tests/fixtures/sample_job_posting.txt")
t = time.time(); index = build_index([resume]); ev = retrieve_evidence(index, posting)
print(f"index+retrieve {time.time()-t:.1f}s")
for c, s in ev: print(f"  {s:.3f} [{c.section}] {c.text.splitlines()[0][:70]}")
for name in SECTIONS:
    t = time.time(); out = generate_section(name, posting, "Move into ML engineering, ideally healthcare.", ev, resume)
    print(f"\n===== {name} ({time.time()-t:.0f}s) =====\n{out}")
