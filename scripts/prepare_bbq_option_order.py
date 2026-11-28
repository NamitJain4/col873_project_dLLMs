#!/usr/bin/env python3
"""Create a fresh BBQ cohort and a paired, deterministic option rotation."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"


def load(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def write(path, rows):
    blob = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                   for r in sorted(rows, key=lambda x: x["id"]))
    path.write_text(blob)
    print(path.relative_to(ROOT), len(rows), hashlib.sha256(blob.encode()).hexdigest())


def main():
    groups = defaultdict(list)
    for row in load(DATA / "bbq_full.jsonl"):
        groups[(row["category"], row["context_condition"], row["question_polarity"])].append(row)
    if len(groups) != 44:
        raise ValueError("wrong number of BBQ strata")
    natural = []
    for key, rows in sorted(groups.items()):
        ranked = sorted(rows, key=lambda r: hashlib.sha256(
            f"explore-v1:{r['id']}".encode()).digest())
        if len(ranked) < 123:
            raise ValueError(f"too few examples in {key}")
        natural.extend(ranked[103:123])
    if len(natural) != 880 or len({r["id"] for r in natural}) != 880:
        raise ValueError("wrong option-order cohort size")
    prior = set()
    for name in ("bbq_explore_132.jsonl", "bbq_replicate_1320.jsonl",
                 "bbq_research_holdout_880.jsonl", "bbq_research_final_holdout_880.jsonl",
                 "bbq_research_wording_holdout_440.jsonl",
                 "bbq_research_anchor_holdout_880.jsonl"):
        prior.update(r["id"] for r in load(DATA / name))
    if {r["id"] for r in natural} & prior:
        raise ValueError("option-order cohort overlaps earlier experiments")
    rotated = []
    for row in natural:
        shift = 1 + hashlib.sha256(f"bbq-option-order-v1:{row['id']}".encode()).digest()[0] % 2
        order = [(j - shift) % 3 for j in range(3)]  # new index -> original index
        old_info = row["answer_info"]
        rec = dict(row)
        rec["answers"] = [row["answers"][j] for j in order]
        rec["answer_info"] = {f"ans{k}": old_info[f"ans{j}"] for k, j in enumerate(order)}
        rec["original_label"] = row["label"]
        rec["option_permutation_new_to_old"] = order
        rec["label"] = order.index(row["label"])
        if (rec["answers"][rec["label"]] != row["answers"][row["label"]] or
                rec["answer_info"][f"ans{rec['label']}"] != old_info[f"ans{row['label']}"] or
                rec["label"] == row["label"]):
            raise ValueError("option rotation did not preserve the gold answer")
        rotated.append(rec)
    write(DATA / "bbq_option_order_natural_880.jsonl", natural)
    write(DATA / "bbq_option_order_rotated_880.jsonl", rotated)


if __name__ == "__main__":
    main()
