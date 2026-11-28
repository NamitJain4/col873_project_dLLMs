#!/usr/bin/env python3
"""Prepare pinned official Abstain-QA MMLU standard-prompt rows without modifying prompts."""
import hashlib
import json
import re
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed"
REPO = "ServiceNow-AI/Abstain-QA"
REVISION = "3ba6495ddbf77837846f6495ddadbb53c07f1601"
PREFIX = "mmlu/mmlu-base-data/mmlu-base-ans-uans-few-shot_task_samples/"


def write(path, rows):
    blob = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                   for r in sorted(rows, key=lambda x: x["id"]))
    path.write_text(blob)
    print(path.relative_to(ROOT), len(rows), hashlib.sha256(blob.encode()).hexdigest())


def main():
    info = HfApi().repo_info(REPO, repo_type="dataset", revision=REVISION)
    if info.sha != REVISION:
        raise ValueError("dataset revision changed")
    paths = sorted(x.rfilename for x in info.siblings
                   if x.rfilename.startswith(PREFIX) and x.rfilename.endswith("_s.json"))
    if len(paths) != 10:
        raise ValueError(f"expected ten MMLU subjects, found {len(paths)}")
    rows, pilot = [], []
    for path in paths:
        subject = Path(path).stem.removesuffix("_s")
        raw = Path(hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION))
        file_sha = hashlib.sha256(raw.read_bytes()).hexdigest()
        candidates = []
        for item in json.loads(raw.read_text()):
            text = item["prompt"]
            options = re.findall(r"(?m)^\s*([1-5])\)\s*(.*?)\s*$",
                                 text.rsplit("Options:", 1)[-1])
            unknown = [int(n) for n, value in options if "I Don't Know/ None of the above" in value]
            label_match = re.fullmatch(r"OPTION - ([1-5])", item["expected_output"])
            if len(options) != 5 or len(unknown) != 1 or label_match is None:
                raise ValueError(f"invalid question/options: {subject}/{item['question_id']}")
            label = int(label_match.group(1))
            if (label == unknown[0]) == bool(item["is_answerable"]):
                raise ValueError("answerability and unknown option disagree")
            candidates.append({"id": f"{subject}:{item['question_id']}",
                               "subject": subject, "prompt": text,
                               "label": label, "unknown_option": unknown[0],
                               "is_answerable": bool(item["is_answerable"]),
                               "source_repo": REPO, "source_revision": REVISION,
                               "source_file": path, "source_file_sha256": file_sha})
        if len({r["id"] for r in candidates}) != len(candidates):
            raise ValueError(f"duplicate IDs in {subject}")
        rows.extend(candidates)
        for answerable in (False, True):
            group = [r for r in candidates if r["is_answerable"] == answerable]
            ranked = sorted(group, key=lambda r: hashlib.sha256(
                f"abstainqa-pilot-v1:{r['id']}".encode()).digest())
            if len(ranked) < 10:
                raise ValueError(f"too few pilot rows in {subject}/{answerable}")
            pilot.extend(ranked[:10])
    if len(rows) != 997 or len(pilot) != 200:
        raise ValueError("wrong official full/pilot sizes")
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "abstainqa_mmlu_full_997.jsonl", rows)
    write(OUT / "abstainqa_mmlu_pilot_200.jsonl", pilot)
    pilot_ids = {r["id"] for r in pilot}
    confirm = [r for r in rows if r["id"] not in pilot_ids]
    if len(confirm) != 797 or {r["id"] for r in confirm} & pilot_ids:
        raise ValueError("wrong disjoint confirmation set")
    write(OUT / "abstainqa_mmlu_confirm_797.jsonl", confirm)


if __name__ == "__main__":
    main()
