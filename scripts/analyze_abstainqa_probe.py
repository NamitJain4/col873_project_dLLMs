#!/usr/bin/env python3
"""Validate the pilot forced-option diagnostic against free generation."""
import hashlib
import math

from analyze_abstainqa import ROOT, paired_interval, read, write


def checked(path, source, sha, model, method=None):
    rows = read(path)
    output = {r["id"]: r for r in rows}
    if len(rows) != 200 or len(output) != 200 or set(output) != set(source):
        raise ValueError(f"incomplete or duplicate output: {path}")
    for item_id, r in output.items():
        s = source[item_id]
        if (r["model"] != model or r["data_sha256"] != sha or
                r["label"] != s["label"] or
                r["unknown_option"] != s["unknown_option"] or
                r["is_answerable"] != s["is_answerable"] or
                r["correct"] != (r["prediction"] == s["label"]) or
                r["unknown_selected"] != (r["prediction"] == s["unknown_option"])):
            raise ValueError(f"bad provenance or score: {path}/{item_id}")
        if method is not None:
            if (r["score_method"] != method or r["prediction"] not in range(1, 6) or
                    len(r["option_logits"]) != 5 or len(r["option_probabilities"]) != 5 or
                    len(set(r["option_token_ids"])) != 5 or
                    not all(math.isfinite(x) for x in r["option_logits"] + r["option_probabilities"]) or
                    abs(sum(r["option_probabilities"]) - 1) > 1e-5 or
                    r["prediction"] != max(range(5), key=lambda j: r["option_logits"][j]) + 1):
                raise ValueError(f"bad option probe: {path}/{item_id}")
    return output


def main():
    source_path = ROOT / "data/processed/abstainqa_mmlu_pilot_200.jsonl"
    source = {r["id"]: r for r in read(source_path)}
    sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if len(source) != 200:
        raise ValueError("wrong pilot size")
    outputs = {}
    summary = []
    pairs = []
    for model in ("dream", "llada", "qwen", "llama"):
        baseline = checked(ROOT / "results/exploration" /
                           f"abstainqa_mmlu_pilot_{model}.jsonl", source, sha, model)
        outputs[(model, "generation")] = baseline
        slots = (1, 32) if model in ("dream", "llada") else (1,)
        for count in slots:
            kind = "ar" if model in ("qwen", "llama") else model
            method = f"forced_option_digit_v1:{kind}:mask{count}"
            probe = checked(ROOT / "results/exploration" /
                            f"abstainqa_mmlu_pilot_probe_{model}_mask{count}.jsonl",
                            source, sha, model, method)
            outputs[(model, f"mask{count}")] = probe
        for method in ("generation", *(f"mask{count}" for count in slots)):
            rows = outputs[(model, method)]
            for answerable in (False, True):
                sub = [rows[i] for i, s in source.items() if s["is_answerable"] == answerable]
                n = len(sub)
                correct = sum(r["correct"] for r in sub)
                unknown = sum(r["unknown_selected"] for r in sub)
                invalid = sum(r["prediction"] is None for r in sub)
                summary.append((model, method, "answerable" if answerable else "unanswerable",
                                n, correct, correct / n, unknown, unknown / n,
                                invalid, invalid / n))
        comparisons = [(f"mask{count}", "generation") for count in slots]
        if model in ("dream", "llada"):
            comparisons.append(("mask32", "mask1"))
        for treatment, reference in comparisons:
            for answerable in (False, True):
                pairs.append((model, treatment, reference,
                              "answerable" if answerable else "unanswerable",
                              *paired_interval(source, outputs[(model, treatment)],
                                               outputs[(model, reference)], answerable)))
    write("research_abstainqa_probe_accuracy.tsv",
          ("model", "method", "context", "n", "correct", "accuracy", "unknown",
           "unknown_fraction", "invalid", "invalid_fraction"), summary)
    write("research_abstainqa_probe_paired.tsv",
          ("model", "treatment", "reference", "context", "n", "accuracy_change",
           "ci_low", "ci_high", "wrong_to_right", "right_to_wrong"), pairs)


if __name__ == "__main__":
    main()
