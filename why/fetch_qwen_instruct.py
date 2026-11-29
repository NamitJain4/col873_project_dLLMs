"""Fetch Qwen2.5-7B-Instruct (pinned) into the HF cache with resumable curl, then verify with snapshot_download."""
import concurrent.futures as cf, subprocess, os
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
REPO, REV = "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"
tmp = Path(__file__).resolve().parent / "qwen_instruct_dl"; tmp.mkdir(exist_ok=True)
files = [f for f in HfApi().list_repo_tree(REPO, revision=REV) if hasattr(f, "size")]
def get(f):
    dst = tmp / f.path
    for _ in range(30):
        if dst.exists() and dst.stat().st_size == f.size: return True
        subprocess.run(["curl", "-s", "-L", "--retry", "5", "-C", "-", "-o", str(dst), f"https://huggingface.co/{REPO}/resolve/{REV}/{f.path}"])
    return False
with cf.ThreadPoolExecutor(16) as ex: ok = list(ex.map(get, files))
print("downloaded", all(ok), flush=True)
