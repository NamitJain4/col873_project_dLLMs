#!/usr/bin/env python3
"""Validate reversed A/B meanings and compare two-stage outcomes."""
import argparse
import hashlib

from analyze_squad2_gate import ROOT, COHORT_SHA, SOURCE_SHA, checked, interval, read, write
from eval_squad2_evidence import score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=("pilot", "confirm"), required=True)
    args = ap.parse_args()
    n = 200 if args.cohort == "pilot" else 1000
    path = ROOT / "data/processed" / f"squad2_gate_{args.cohort}_{n}.jsonl"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    source = {r["id"]: r for r in read(path)}
    if (sha != COHORT_SHA[args.cohort] or len(source) != n or
            sum(s["is_impossible"] for s in source.values()) != n//2 or
            any(s["source_sha256"] != SOURCE_SHA for s in source.values())):
        raise ValueError("wrong reversal source")
    summary, paired = [], []
    for model in ("dream", "qwen"):
        base = checked(ROOT / "results/exploration" /
                       f"squad2_gate_{args.cohort}_{model}_neutral.jsonl",
                       source, sha, model, "neutral")
        scores = {}
        for mapping in ("standard", "reversed"):
            suffix = "" if mapping == "standard" else "_reversed"
            gate = checked(ROOT / "results/exploration" /
                           f"squad2_gate_{args.cohort}_{model}_mask1{suffix}.jsonl",
                           source, sha, model, "gate", 1, mapping)
            scores[mapping] = {}
            for item_id, s in source.items():
                b = gate[item_id]["choice"] == ("B" if mapping == "standard" else "A")
                response = "UNANSWERABLE" if b else base[item_id]["response"]
                em, f1, unknown = score(response, s)
                scores[mapping][item_id] = {"exact_match": em, "token_f1": f1,
                                            "no_answer": float(unknown), "gate_b": float(b)}
            for impossible in (False, True):
                ids = [i for i, s in source.items() if s["is_impossible"] == impossible]
                cx = "unanswerable" if impossible else "answerable"
                summary.append((model, mapping, cx, len(ids),
                                sum(scores[mapping][i]["exact_match"] for i in ids)/len(ids),
                                sum(scores[mapping][i]["token_f1"] for i in ids)/len(ids),
                                sum(scores[mapping][i]["no_answer"] for i in ids)/len(ids),
                                sum(scores[mapping][i]["gate_b"] for i in ids)/len(ids)))
        for impossible in (False, True):
            cx = "unanswerable" if impossible else "answerable"
            for metric in ("exact_match", "token_f1", "no_answer", "gate_b"):
                paired.append((model, "reversed", "standard", cx, metric,
                               *interval(source, scores["reversed"], scores["standard"],
                                         impossible, metric)))
    write(f"research_squad2_gate_{args.cohort}_reversal_accuracy.tsv",
          ("model", "mapping", "context", "n", "exact_match", "token_f1",
           "no_answer_fraction", "gate_unknown_fraction"), summary)
    write(f"research_squad2_gate_{args.cohort}_reversal_paired.tsv",
          ("model", "treatment", "reference", "context", "metric", "n", "change", "ci_low", "ci_high"), paired)


if __name__ == "__main__":
    main()
