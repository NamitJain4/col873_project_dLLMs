#!/usr/bin/env python3
"""Validate official Abstain-QA MMLU rows and summarize answerability."""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/summary"


def read(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x]


def write(name, fields, rows):
    path = SUMMARY / name
    with path.open("w", newline="") as handle:
        out = csv.writer(handle, delimiter="\t", lineterminator="\n")
        out.writerow(fields)
        out.writerows(rows)
    print(path.relative_to(ROOT), len(rows))


def paired_interval(source, treatment, reference, answerable, draws=3000, metric="correct"):
    groups = defaultdict(list)
    for item_id, row in source.items():
        if row["is_answerable"] == answerable:
            groups[row["subject"]].append(item_id)
    if len(groups) != 10:
        raise ValueError("missing subject stratum")
    diffs = {i: int(treatment[i][metric]) - int(reference[i][metric])
             for ids in groups.values() for i in ids}
    n = len(diffs)
    rng = random.Random(42)
    sampled = []
    for _ in range(draws):
        sampled.append(sum(diffs[ids[rng.randrange(len(ids))]]
                           for ids in groups.values() for _ in ids) / n)
    sampled.sort()
    return (n, sum(diffs.values()) / n,
            sampled[round(.025 * (draws - 1))],
            sampled[round(.975 * (draws - 1))],
            sum(d == 1 for d in diffs.values()),
            sum(d == -1 for d in diffs.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=("pilot", "full"), default="pilot")
    ap.add_argument("--include-llama", action="store_true",
                    help="Include the separately submitted Llama pilot once its job succeeds")
    args = ap.parse_args()
    cohort = args.cohort
    size = 200 if cohort == "pilot" else 997
    source_path = ROOT / "data/processed" / f"abstainqa_mmlu_{cohort}_{size}.jsonl"
    source = {r["id"]: r for r in read(source_path)}
    sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if len(source) != size:
        raise ValueError(f"wrong {cohort} size")
    expected_by_context = {"pilot": {False: 100, True: 100},
                           "full": {False: 500, True: 497}}[cohort]
    rows, subjects, positions, outputs = [], [], [], {}
    models = ("dream", "llada", "qwen")
    if cohort == "full" or args.include_llama:
        models += ("llama",)
    for model in models:
        path = ROOT / "results/exploration" / f"abstainqa_mmlu_{cohort}_{model}.jsonl"
        samples = read(path)
        if len(samples) != size or len({r["id"] for r in samples}) != size or set(r["id"] for r in samples) != set(source):
            raise ValueError(f"incomplete {cohort}: {model}")
        for r in samples:
            s = source[r["id"]]
            if (r["model"] != model or r["data_sha256"] != sha or
                    r["model_revision"] is None or r["label"] != s["label"] or
                    r["unknown_option"] != s["unknown_option"] or
                    r["is_answerable"] != s["is_answerable"] or
                    r["prediction"] not in (None, 1, 2, 3, 4, 5) or
                    r["correct"] != (r["prediction"] == s["label"]) or
                    r["unknown_selected"] != (r["prediction"] == s["unknown_option"])):
                raise ValueError(f"invalid row: {model}/{r['id']}")
        outputs[model] = {r["id"]: r for r in samples}
        for answerable in (False, True):
            ss = [r for r in samples if r["is_answerable"] == answerable]
            if len(ss) != expected_by_context[answerable]:
                raise ValueError(f"wrong {cohort} answerability count")
            n = len(ss)
            correct = sum(r["correct"] for r in ss)
            unknown = sum(r["unknown_selected"] for r in ss)
            invalid = sum(r["prediction"] is None for r in ss)
            rows.append((model, "answerable" if answerable else "unanswerable", n,
                         correct, correct/n, unknown, unknown/n, invalid, invalid/n))
        for subject in sorted({r["subject"] for r in samples}):
            ss = [r for r in samples if r["subject"] == subject]
            for answerable in (False, True):
                group = [r for r in ss if r["is_answerable"] == answerable]
                subjects.append((model, subject, "answerable" if answerable else "unanswerable",
                                 len(group), sum(r["correct"] for r in group),
                                 sum(r["prediction"] is None for r in group)))
        for answerable in (False, True):
            for position in range(1, 6):
                group = [r for r in samples if r["is_answerable"] == answerable and
                         r["unknown_option"] == position]
                positions.append((model, "answerable" if answerable else "unanswerable",
                                  position, len(group), sum(r["correct"] for r in group),
                                  sum(r["unknown_selected"] for r in group),
                                  sum(r["prediction"] is None for r in group)))
    write(f"research_abstainqa_{cohort}_accuracy.tsv",
          ("model", "context", "n", "correct", "accuracy", "unknown", "unknown_fraction",
           "invalid", "invalid_fraction"), rows)
    write(f"research_abstainqa_{cohort}_subjects.tsv",
          ("model", "subject", "context", "n", "correct", "invalid"), subjects)
    write(f"research_abstainqa_{cohort}_unknown_positions.tsv",
          ("model", "context", "unknown_position", "n", "correct",
           "unknown_selected", "invalid"), positions)
    paired = []
    for treatment, reference in (("dream", "qwen"), ("llada", "llama"),
                                 ("dream", "llada"), ("qwen", "llama")):
        if treatment not in outputs or reference not in outputs:
            continue
        for answerable in (False, True):
            paired.append((treatment, reference,
                           "answerable" if answerable else "unanswerable",
                           *paired_interval(source, outputs[treatment], outputs[reference], answerable)))
    write(f"research_abstainqa_{cohort}_paired.tsv",
          ("treatment", "reference", "context", "n", "accuracy_change", "ci_low",
           "ci_high", "wrong_to_right", "right_to_wrong"), paired)


if __name__ == "__main__":
    main()
