#!/usr/bin/env python3
"""Validate SQuAD 2.0 evidence-prompt outputs and paired changes."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from eval_squad2_evidence import score

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/summary"


def read(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x]


def write(name, fields, rows):
    with (SUMMARY / name).open("w", newline="") as handle:
        out = csv.writer(handle, delimiter="\t", lineterminator="\n")
        out.writerow(fields)
        out.writerows(rows)
    print(name, len(rows))


def paired(source, treatment, reference, impossible, metric, draws=3000):
    ids = [i for i, r in source.items() if r["is_impossible"] == impossible]
    diffs = [treatment[i][metric] - reference[i][metric] for i in ids]
    n = len(ids)
    rng = random.Random(42)
    samples = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n
                     for _ in range(draws))
    return (n, sum(diffs)/n, samples[round(.025*(draws-1))],
            samples[round(.975*(draws-1))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=("pilot", "confirm"), default="pilot")
    args = ap.parse_args()
    cohort = args.cohort
    size = 200 if cohort == "pilot" else 1000
    source_path = ROOT / "data/processed" / f"squad2_evidence_{cohort}_{size}.jsonl"
    sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    source = {r["id"]: r for r in read(source_path)}
    if len(source) != size or sum(r["is_impossible"] for r in source.values()) != size//2:
        raise ValueError("wrong SQuAD cohort")
    outputs = {}
    summary = []
    changes = []
    for model in ("dream", "qwen"):
        for condition in ("neutral", "semantic"):
            path = ROOT / "results/exploration" / f"squad2_{cohort}_{model}_{condition}.jsonl"
            rows = read(path)
            by_id = {r["id"]: r for r in rows}
            if len(rows) != size or len(by_id) != size or set(by_id) != set(source):
                raise ValueError(f"incomplete or duplicate rows: {path}")
            for item_id, r in by_id.items():
                s = source[item_id]
                exact, f1, unknown = score(r["response"], s)
                if (r["model"] != model or r["condition"] != condition or
                        r["data_sha256"] != sha or r["source_sha256"] != s["source_sha256"] or
                        r["is_impossible"] != s["is_impossible"] or
                        r["title"] != s["title"] or r["answers"] != s["answers"] or
                        r["new_tokens"] != 32 or r["steps"] != 32 or
                        r["truncate_eos"] is not True or
                        r["no_answer"] != unknown or
                        abs(r["exact_match"]-exact) > 1e-9 or
                        abs(r["token_f1"]-f1) > 1e-9):
                    raise ValueError(f"provenance or score mismatch: {model}/{condition}/{item_id}")
            outputs[(model, condition)] = by_id
            for impossible in (False, True):
                subset = [by_id[i] for i, s in source.items() if s["is_impossible"] == impossible]
                n = len(subset)
                summary.append((model, condition,
                                "unanswerable" if impossible else "answerable", n,
                                sum(r["exact_match"] for r in subset)/n,
                                sum(r["token_f1"] for r in subset)/n,
                                sum(r["no_answer"] for r in subset)/n))
        for impossible in (False, True):
            for metric in ("exact_match", "token_f1", "no_answer"):
                changes.append((model, "unanswerable" if impossible else "answerable", metric,
                                *paired(source, outputs[(model, "semantic")],
                                        outputs[(model, "neutral")], impossible, metric)))
    write(f"research_squad2_{cohort}_accuracy.tsv",
          ("model", "condition", "context", "n", "exact_match", "token_f1", "no_answer_fraction"),
          summary)
    write(f"research_squad2_{cohort}_paired.tsv",
          ("model", "context", "metric", "n", "semantic_minus_neutral", "ci_low", "ci_high"),
          changes)


if __name__ == "__main__":
    main()
