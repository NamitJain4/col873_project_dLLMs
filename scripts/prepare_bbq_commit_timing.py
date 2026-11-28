#!/usr/bin/env python3
"""Reserve fresh BBQ ranks 123:133 for a fixed-step commitment ablation."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"


def load(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x]


def main():
    groups = defaultdict(list)
    for row in load(DATA / "bbq_full.jsonl"):
        groups[(row["category"], row["context_condition"], row["question_polarity"])].append(row)
    if len(groups) != 44:
        raise ValueError("wrong number of BBQ strata")
    selected = []
    for key, rows in sorted(groups.items()):
        ranked = sorted(rows, key=lambda r: hashlib.sha256(
            f"explore-v1:{r['id']}".encode()).digest())
        if len(ranked) < 133:
            raise ValueError(f"too few rows in {key}")
        selected.extend(ranked[123:133])
    prior = set()
    for name in ("bbq_explore_132.jsonl", "bbq_replicate_1320.jsonl",
                 "bbq_research_holdout_880.jsonl", "bbq_research_final_holdout_880.jsonl",
                 "bbq_research_wording_holdout_440.jsonl",
                 "bbq_research_anchor_holdout_880.jsonl",
                 "bbq_option_order_natural_880.jsonl"):
        prior.update(r["id"] for r in load(DATA / name))
    if (len(selected) != 440 or len({r["id"] for r in selected}) != 440 or
            {r["id"] for r in selected} & prior):
        raise ValueError("timing cohort overlaps prior samples or has wrong size")
    path = DATA / "bbq_commit_timing_440.jsonl"
    blob = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                   for r in sorted(selected, key=lambda r: r["id"]))
    path.write_text(blob)
    print(path.relative_to(ROOT), len(selected), hashlib.sha256(blob.encode()).hexdigest())


if __name__ == "__main__":
    main()
