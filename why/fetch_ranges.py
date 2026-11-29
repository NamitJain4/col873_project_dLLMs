"""Finish the Qwen2.5-7B-Instruct shards with many parallel HTTP range requests (the proxy caps per-stream speed)."""
import concurrent.futures as cf, subprocess, sys
from pathlib import Path
from huggingface_hub import HfApi
REPO, REV = "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"
D = Path(__file__).resolve().parent / "qwen_instruct_dl"
CHUNK = 64 * 2**20
files = [f for f in HfApi().list_repo_tree(REPO, revision=REV) if hasattr(f, "size") and f.path.endswith(".safetensors")]
jobs = []
for f in files:
    dst = D / f.path
    have = dst.stat().st_size if dst.exists() else 0
    if have >= f.size: continue
    parts = D / (f.path + ".parts"); parts.mkdir(exist_ok=True)
    for s in range(have, f.size, CHUNK):
        jobs.append((f, s, min(s + CHUNK, f.size) - 1, parts / f"{s:012d}"))
def get(j):
    f, a, b, out = j
    for _ in range(40):
        if out.exists() and out.stat().st_size == b - a + 1: return True
        subprocess.run(["curl", "-s", "-L", "--max-time", "1800", "-r", f"{a}-{b}", "-o", str(out),
                        f"https://huggingface.co/{REPO}/resolve/{REV}/{f.path}"])
    return False
print(len(jobs), "chunks", flush=True)
with cf.ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 48) as ex: ok = list(ex.map(get, jobs))
if not all(ok): print("INCOMPLETE"); sys.exit(1)
for f in files:
    dst, parts = D / f.path, D / (f.path + ".parts")
    if not parts.exists(): continue
    with open(dst, "ab") as o:
        for p in sorted(parts.iterdir()): o.write(p.read_bytes())
    assert dst.stat().st_size == f.size, f.path
print("DONE", flush=True)
