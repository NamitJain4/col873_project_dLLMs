#!/usr/bin/env python3
"""Validate fixed Abstain-QA reminder controls and paired answerability changes."""
import argparse
import hashlib

from analyze_abstainqa import ROOT, paired_interval, read, write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=("pilot", "confirm"), default="pilot")
    args = ap.parse_args()
    cohort = args.cohort
    n = 200 if cohort == "pilot" else 797
    source_path = ROOT / "data/processed" / f"abstainqa_mmlu_{cohort}_{n}.jsonl"
    source = {r["id"]: r for r in read(source_path)}
    source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    full_path = ROOT / "data/processed/abstainqa_mmlu_full_997.jsonl"
    full_sha = hashlib.sha256(full_path.read_bytes()).hexdigest()
    expected = {False: 100, True: 100} if cohort == "pilot" else {False: 400, True: 397}
    if len(source) != n or any(sum(s["is_answerable"] == a for s in source.values()) != count
                               for a, count in expected.items()):
        raise ValueError("wrong cue source size or balance")
    outputs = {}
    summary, paired = [], []
    for model in ("dream", "llada", "qwen", "llama"):
        steps = 32 if model == "dream" else 16
        for cue in ("published", "careful", "abstain"):
            if cue == "published":
                path = ROOT / "results/exploration" / f"abstainqa_mmlu_{'pilot' if cohort == 'pilot' else 'full'}_{model}.jsonl"
                rows = [r for r in read(path) if r["id"] in source]
                expected_sha = source_sha if cohort == "pilot" else full_sha
            else:
                path = ROOT / "results/exploration" / f"abstainqa_mmlu_{cohort}_{cue}_{model}.jsonl"
                rows = read(path)
                expected_sha = source_sha
            by_id = {r["id"]: r for r in rows}
            if len(rows) != n or len(by_id) != n or set(by_id) != set(source):
                raise ValueError(f"incomplete/duplicate cue output: {path}")
            for item_id, r in by_id.items():
                s = source[item_id]
                if (r["model"] != model or r["data_sha256"] != expected_sha or
                        r.get("cue", "published") != cue or r["steps"] != steps or
                        r["new_tokens"] != 32 or r["label"] != s["label"] or
                        r["unknown_option"] != s["unknown_option"] or
                        r["is_answerable"] != s["is_answerable"] or
                        r["prediction"] not in (None, 1, 2, 3, 4, 5) or
                        r["correct"] != (r["prediction"] == s["label"]) or
                        r["unknown_selected"] != (r["prediction"] == s["unknown_option"])):
                    raise ValueError(f"bad cue score/provenance: {model}/{cue}/{item_id}")
            outputs[(model, cue)] = by_id
            for answerable in (False, True):
                group = [by_id[i] for i, s in source.items() if s["is_answerable"] == answerable]
                count = len(group)
                correct = sum(r["correct"] for r in group)
                unknown = sum(r["unknown_selected"] for r in group)
                invalid = sum(r["prediction"] is None for r in group)
                summary.append((model, cue, "answerable" if answerable else "unanswerable",
                                count, correct, correct/count, unknown, unknown/count,
                                invalid, invalid/count))
        for treatment, reference in (("abstain", "careful"),
                                     ("abstain", "published"),
                                     ("careful", "published")):
            for answerable in (False, True):
                for metric in ("correct", "unknown_selected"):
                    paired.append((model, treatment, reference,
                                   "answerable" if answerable else "unanswerable", metric,
                                   *paired_interval(source, outputs[(model, treatment)],
                                                    outputs[(model, reference)], answerable,
                                                    metric=metric)))
    write(f"research_abstainqa_cue_{cohort}_accuracy.tsv",
          ("model", "cue", "context", "n", "correct", "accuracy", "unknown",
           "unknown_fraction", "invalid", "invalid_fraction"), summary)
    write(f"research_abstainqa_cue_{cohort}_paired.tsv",
          ("model", "treatment", "reference", "context", "metric", "n", "change",
           "ci_low", "ci_high", "wrong_to_right", "right_to_wrong"), paired)


if __name__ == "__main__":
    main()
