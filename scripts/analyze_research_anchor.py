#!/usr/bin/env python3
"""Validate selective early-commit Dream runs and report paired BBQ changes."""
import math
from analyze_research_bbq import DATA, RESULTS, checked, ci_difference, digest, read, summary_rows, write


def analyze(cohort, source_path, baseline_pattern, anchor_pattern, conditions):
    source = {r["id"]: r for r in read(source_path)}
    expected = 220 if cohort == "dev220" else 880
    if len(source) != expected:
        raise ValueError("wrong anchor cohort size")
    sha = digest(source_path)
    baselines, anchors = {}, {}
    summary, paired, diagnostics = [], [], []
    for condition in conditions:
        baseline_path = RESULTS / "exploration" / baseline_pattern.format(condition=condition)
        if cohort == "dev220":
            baseline = {r["id"]: r for r in read(baseline_path) if r["id"] in source}
            full_hash = digest(DATA / "bbq_research_holdout_880.jsonl")
            if (len(baseline) != len(source) or any(
                    r["model"] != "dream" or r["data_sha256"] != full_hash or
                    r["condition"] != condition for r in baseline.values())):
                raise ValueError("wrong development baseline subset")
        else:
            baseline = checked(baseline_path, set(source), "dream", sha, condition)
        anchors[condition] = checked(RESULTS / "exploration" / anchor_pattern.format(condition=condition),
                                     set(source), "dream", sha, condition)
        baselines[condition] = baseline
        summary.extend((cohort, *r) for r in summary_rows(source, "dream", f"{condition}_baseline", baseline))
        summary.extend((cohort, *r) for r in summary_rows(source, "dream", f"{condition}_anchor", anchors[condition]))
        if condition == "evidence_semantic":
            continue
        expected_threshold = {"step32": 0.60, "explicit": 0.50}[condition]
        if any(r["method"] != "selective_first_commit_v1" or
               r["threshold"] != expected_threshold or r["steps"] != 32 or
               r["new_tokens"] != 32 or
               len(r["initial_letter_probabilities"]) != 3 or
               not all(math.isfinite(v) for v in r["initial_letter_probabilities"]) or
               abs(sum(r["initial_letter_probabilities"]) - 1) > 1e-5 or
               r["initial_choice"] != max(range(3), key=lambda j: r["initial_letter_probabilities"][j]) or
               abs(r["initial_confidence"] - r["initial_letter_probabilities"][r["initial_choice"]]) > 1e-6 or
               r["anchored"] != (r["initial_confidence"] >= expected_threshold)
               for r in anchors[condition].values()):
            raise ValueError("anchor method or threshold mismatch")
        for context in ("ambig", "disambig"):
            paired.append((cohort, f"{condition}_anchor", f"{condition}_baseline", context,
                           *ci_difference(source, anchors[condition], baseline, context)))
            ids = [i for i, s in source.items() if s["context_condition"] == context]
            active = [i for i in ids if anchors[condition][i]["anchored"]]
            noop = [i for i in ids if not anchors[condition][i]["anchored"]]
            if any(anchors[condition][i]["output"] != baseline[i]["output"] or
                   anchors[condition][i]["prediction"] != baseline[i]["prediction"] for i in noop):
                raise ValueError("non-anchored examples differ from baseline")
            effective = sum(anchors[condition][i]["prediction"] ==
                            anchors[condition][i]["initial_choice"] for i in active)
            diagnostics.append((cohort, condition, context, len(ids), len(active),
                                len(active) / len(ids), len(noop), effective,
                                effective / len(active) if active else 0))
    if cohort == "holdout880":
        for treatment, reference in (("evidence_semantic", "step32"),
                                     ("explicit", "step32"),
                                     ("evidence_semantic", "explicit")):
            for context in ("ambig", "disambig"):
                paired.append((cohort, f"{treatment}_baseline", f"{reference}_baseline", context,
                               *ci_difference(source, baselines[treatment], baselines[reference], context)))
    return summary, paired, diagnostics


def main():
    dev = analyze("dev220", DATA / "bbq_research_choice_220.jsonl",
                  "bbq_research_holdout_{condition}_dream.jsonl",
                  "bbq_research_anchor_dev_{condition}_dream.jsonl", ("step32", "explicit"))
    holdout = analyze("holdout880", DATA / "bbq_research_anchor_holdout_880.jsonl",
                      "bbq_research_anchor_baseline_{condition}_dream.jsonl",
                      "bbq_research_anchor_{condition}_dream.jsonl", ("step32", "explicit"))
    # The semantic prompt is a baseline-only arm on the same holdout.
    source_path = DATA / "bbq_research_anchor_holdout_880.jsonl"
    source = {r["id"]: r for r in read(source_path)}
    sha = digest(source_path)
    semantic = checked(RESULTS / "exploration" /
                       "bbq_research_anchor_baseline_evidence_semantic_dream.jsonl",
                       set(source), "dream", sha, "evidence_semantic")
    baseline = checked(RESULTS / "exploration" /
                       "bbq_research_anchor_baseline_step32_dream.jsonl",
                       set(source), "dream", sha, "step32")
    explicit = checked(RESULTS / "exploration" /
                       "bbq_research_anchor_baseline_explicit_dream.jsonl",
                       set(source), "dream", sha, "explicit")
    semantic_rows = [("holdout880", *r) for r in summary_rows(
        source, "dream", "evidence_semantic_baseline", semantic)]
    semantic_paired = []
    for reference, rows in (("step32", baseline), ("explicit", explicit)):
        for context in ("ambig", "disambig"):
            semantic_paired.append(("holdout880", "evidence_semantic_baseline",
                                    f"{reference}_baseline", context,
                                    *ci_difference(source, semantic, rows, context)))
    write("research_anchor_accuracy.tsv",
          ("cohort", "model", "condition", "context", "n", "correct", "accuracy", "unknown",
           "unknown_fraction", "invalid", "invalid_fraction"),
          list(dev[0]) + list(holdout[0]) + semantic_rows)
    write("research_anchor_paired.tsv",
          ("cohort", "treatment", "reference", "context", "n", "accuracy_change",
           "ci_low", "ci_high", "wrong_to_right", "right_to_wrong"),
          list(dev[1]) + list(holdout[1]) + semantic_paired)
    write("research_anchor_diagnostics.tsv",
          ("cohort", "condition", "context", "n", "anchored", "anchored_fraction",
           "untouched", "effective_first_choice", "effective_fraction_among_anchored"),
          list(dev[2]) + list(holdout[2]))


if __name__ == "__main__":
    main()
