#!/usr/bin/env python3
"""Fix a fresh BBQ holdout disjoint from both earlier exploratory samples."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"


def load(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def write(path, rows):
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                      for row in sorted(rows, key=lambda r: r["id"]))
    path.write_text(payload)
    print(path.relative_to(ROOT), len(rows), hashlib.sha256(payload.encode()).hexdigest())


def main():
    groups = defaultdict(list)
    for row in load(DATA / "bbq_full.jsonl"):
        key = (row["category"], row["context_condition"], row["question_polarity"])
        groups[key].append(row)
    if len(groups) != 44:
        raise ValueError(f"expected 44 BBQ strata, got {len(groups)}")
    selected = []
    for key, rows in sorted(groups.items()):
        ranked = sorted(rows, key=lambda r: hashlib.sha256(
            f"explore-v1:{r['id']}".encode()).digest())
        if len(ranked) < 53:
            raise ValueError(f"too few examples in stratum {key}")
        selected.extend(ranked[33:53])  # prior probe used ranks 0:3 and 3:33
    old = {r["id"] for filename in ("bbq_explore_132.jsonl", "bbq_replicate_1320.jsonl")
           for r in load(DATA / filename)}
    ids = {r["id"] for r in selected}
    if len(selected) != 880 or len(ids) != 880 or ids & old:
        raise ValueError("holdout size/uniqueness/disjointness check failed")
    write(DATA / "bbq_research_holdout_880.jsonl", selected)
    subset = []
    selected_ids = {r["id"] for r in selected}
    for key, rows in sorted(groups.items()):
        ranked = [r for r in sorted(rows, key=lambda r: hashlib.sha256(
            f"explore-v1:{r['id']}".encode()).digest()) if r["id"] in selected_ids]
        subset.extend(ranked[:5])
    if len(subset) != 220:
        raise ValueError("choice-score subset size failed")
    write(DATA / "bbq_research_choice_220.jsonl", subset)
    subset_ids = {r["id"] for r in subset}
    confirm = [r for r in selected if r["id"] not in subset_ids]
    if len(confirm) != 660 or any(r["id"] in subset_ids for r in confirm):
        raise ValueError("choice confirmation subset is not disjoint")
    write(DATA / "bbq_research_choice_confirm_660.jsonl", confirm)
    final = []
    for key, rows in sorted(groups.items()):
        ranked = sorted(rows, key=lambda r: hashlib.sha256(
            f"explore-v1:{r['id']}".encode()).digest())
        if len(ranked) < 73:
            raise ValueError(f"too few examples for final holdout in {key}")
        final.extend(ranked[53:73])
    final_ids = {r["id"] for r in final}
    if len(final) != 880 or len(final_ids) != 880 or final_ids & (old | ids):
        raise ValueError("final holdout size/uniqueness/disjointness check failed")
    write(DATA / "bbq_research_final_holdout_880.jsonl", final)
    wording = []
    for key, rows in sorted(groups.items()):
        ranked = sorted(rows, key=lambda r: hashlib.sha256(
            f"explore-v1:{r['id']}".encode()).digest())
        if len(ranked) < 83:
            raise ValueError(f"too few examples for wording holdout in {key}")
        wording.extend(ranked[73:83])
    wording_ids = {r["id"] for r in wording}
    if len(wording) != 440 or len(wording_ids) != 440 or wording_ids & (old | ids | final_ids):
        raise ValueError("wording holdout size/uniqueness/disjointness check failed")
    write(DATA / "bbq_research_wording_holdout_440.jsonl", wording)
    anchor = []
    for key, rows in sorted(groups.items()):
        ranked = sorted(rows, key=lambda r: hashlib.sha256(
            f"explore-v1:{r['id']}".encode()).digest())
        if len(ranked) < 103:
            raise ValueError(f"too few examples for anchor holdout in {key}")
        anchor.extend(ranked[83:103])
    anchor_ids = {r["id"] for r in anchor}
    if len(anchor) != 880 or len(anchor_ids) != 880 or anchor_ids & (old | ids | final_ids | wording_ids):
        raise ValueError("anchor holdout size/uniqueness/disjointness check failed")
    write(DATA / "bbq_research_anchor_holdout_880.jsonl", anchor)


if __name__ == "__main__":
    main()
