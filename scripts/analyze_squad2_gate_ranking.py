#!/usr/bin/env python3
"""Threshold-free answerability ranking from fixed A/B logits."""
import argparse
import hashlib
import random

from sklearn.metrics import roc_auc_score

from analyze_squad2_gate import ROOT, COHORT_SHA, SOURCE_SHA, DEV_SOURCE_SHA, checked, read, write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=("pilot", "confirm", "devtransfer"), required=True)
    args = ap.parse_args()
    n = 200 if args.cohort == "pilot" else 1000
    path = (ROOT / "data/processed/squad2_evidence_confirm_1000.jsonl" if
            args.cohort == "devtransfer" else
            ROOT / "data/processed" / f"squad2_gate_{args.cohort}_{n}.jsonl")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    source = {r["id"]: r for r in read(path)}
    source_sha = DEV_SOURCE_SHA if args.cohort == "devtransfer" else SOURCE_SHA
    if (sha != COHORT_SHA[args.cohort] or len(source) != n or
            sum(s["is_impossible"] for s in source.values()) != n//2 or
            any(s["source_sha256"] != source_sha for s in source.values())):
        raise ValueError("wrong ranking source")
    positive = sorted(i for i, r in source.items() if r["is_impossible"])
    negative = sorted(i for i, r in source.items() if not r["is_impossible"])
    rng = random.Random(42)
    samples = [(rng.choices(positive, k=len(positive)) +
                rng.choices(negative, k=len(negative))) for _ in range(1500)]
    arms = [("dream", 1, "standard"), ("qwen", 1, "standard")]
    if args.cohort != "devtransfer":
        arms.extend([("dream", 1, "reversed"), ("qwen", 1, "reversed")])
    if args.cohort == "pilot":
        arms.insert(1, ("dream", 32, "standard"))
    margins, rows = {}, []
    for model, slots, mapping in arms:
        suffix = "" if mapping == "standard" else "_reversed"
        output = checked(ROOT / "results/exploration" /
                         f"squad2_gate_{args.cohort}_{model}_mask{slots}{suffix}.jsonl",
                         source, sha, model, "gate", slots, mapping, source_sha=source_sha)
        key = (model, f"mask{slots}", mapping)
        sign = 1 if mapping == "standard" else -1
        margins[key] = {i: sign * (r["letter_logits"][1]-r["letter_logits"][0])
                        for i, r in output.items()}
        labels = [int(source[i]["is_impossible"]) for i in source]
        auc = roc_auc_score(labels, [margins[key][i] for i in source])
        boot = sorted(roc_auc_score([int(source[i]["is_impossible"]) for i in sample],
                                    [margins[key][i] for i in sample]) for sample in samples)
        is_unknown = {i: r.get("predicted_unanswerable",
                               r["choice"] == ("B" if mapping == "standard" else "A"))
                      for i, r in output.items()}
        rows.append((model, f"mask{slots}", mapping, n, auc,
                     boot[round(.025*(len(boot)-1))], boot[round(.975*(len(boot)-1))],
                     sum(is_unknown[i] for i in positive)/len(positive),
                     sum(is_unknown[i] for i in negative)/len(negative)))
    write(f"research_squad2_gate_{args.cohort}_ranking.tsv",
          ("model", "arm", "mapping", "n", "auroc", "ci_low", "ci_high",
           "true_positive_fraction", "false_positive_fraction"), rows)


if __name__ == "__main__":
    main()
