#!/usr/bin/env python3
"""Validate matched semantic evidence prompts across the assigned models."""
from analyze_research_bbq import (DATA, RESULTS, checked, ci_difference,
                                  ci_linear_contrast, digest, read, summary_rows, write)


def main():
    path = DATA / "bbq_research_anchor_holdout_880.jsonl"
    source = {r["id"]: r for r in read(path)}
    sha = digest(path)
    if len(source) != 880:
        raise ValueError("wrong source count")
    outputs = {}
    summary = []
    paired = []
    for model in ("dream", "llada", "qwen", "llama"):
        for condition in ("step32", "evidence_semantic"):
            stem = (f"bbq_research_anchor_baseline_{condition}_dream.jsonl"
                    if model == "dream" else
                    f"bbq_semantic_cross_{condition}_{model}.jsonl")
            output = checked(RESULTS / "exploration" / stem,
                             set(source), model, sha, condition)
            if any(r["new_tokens"] != 32 or r["steps"] != 32 or
                   r["chat"] is not True for r in output.values()):
                raise ValueError(f"wrong generation settings: {model}/{condition}")
            outputs[(model, condition)] = output
            summary.extend(summary_rows(source, model, condition, output))
        for context in ("ambig", "disambig"):
            paired.append((model, "evidence_semantic", "step32", context,
                           *ci_difference(source, outputs[(model, "evidence_semantic")],
                                          outputs[(model, "step32")], context)))
    interactions = []
    for model in ("llada", "qwen", "llama"):
        for context in ("ambig", "disambig"):
            contrast = ci_linear_contrast(source,
                [(1, outputs[("dream", "evidence_semantic")]),
                 (-1, outputs[("dream", "step32")]),
                 (-1, outputs[(model, "evidence_semantic")]),
                 (1, outputs[(model, "step32")])], context)
            interactions.append(("dream", model, context, *contrast))
    write("research_semantic_crossmodel_accuracy.tsv",
          ("model", "condition", "context", "n", "correct", "accuracy", "unknown",
           "unknown_fraction", "invalid", "invalid_fraction"), summary)
    write("research_semantic_crossmodel_paired.tsv",
          ("model", "treatment", "reference", "context", "n", "accuracy_change",
           "ci_low", "ci_high", "wrong_to_right", "right_to_wrong"), paired)
    write("research_semantic_crossmodel_interaction.tsv",
          ("focal_model", "comparator_model", "context", "n", "difference_in_changes",
           "ci_low", "ci_high"), interactions)


if __name__ == "__main__":
    main()
