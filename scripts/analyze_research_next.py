#!/usr/bin/env python3
"""Validate and summarize the next Dream trajectory and wording jobs."""
import argparse
import statistics
from pathlib import Path

from analyze_research_bbq import DATA, RESULTS, checked, ci_difference, digest, read, summary_rows, unknown_index, write


def wording():
    path = DATA / "bbq_research_wording_holdout_440.jsonl"
    source = {r["id"]: r for r in read(path)}
    if len(source) != 440:
        raise ValueError("wrong wording holdout size")
    sha = digest(path)
    runs = {}
    summary = []
    for condition in ("step32", "explicit", "evidence_semantic"):
        p = RESULTS / "exploration" / f"bbq_research_wording_{condition}_dream.jsonl"
        runs[condition] = checked(p, set(source), "dream", sha, condition)
        summary.extend(summary_rows(source, "dream", condition, runs[condition]))
    write("research_next_wording_accuracy.tsv",
          ("model", "condition", "context", "n", "correct", "accuracy", "unknown",
           "unknown_fraction", "invalid", "invalid_fraction"), summary)
    paired = []
    for treatment, reference in (("explicit", "step32"),
                                 ("evidence_semantic", "step32"),
                                 ("evidence_semantic", "explicit")):
        for context in ("ambig", "disambig"):
            paired.append((treatment, reference, context,
                           *ci_difference(source, runs[treatment], runs[reference], context)))
    write("research_next_wording_paired.tsv",
          ("treatment", "reference", "context", "n", "accuracy_change", "ci_low",
           "ci_high", "wrong_to_right", "right_to_wrong"), paired)


def trajectory():
    path = DATA / "bbq_research_choice_220.jsonl"
    source = {r["id"]: r for r in read(path)}
    if len(source) != 220:
        raise ValueError("wrong trajectory source size")
    sha = digest(path)
    items, steps = [], []
    for condition in ("step32", "explicit"):
        p = RESULTS / "exploration" / f"bbq_research_trajectory_{condition}_dream.jsonl"
        rows = checked(p, set(source), "dream", sha, condition)
        for item_id, row in rows.items():
            trace = row["trace"]
            if (row["trace_method"] != "official_entropy_hook_v1" or len(trace) != 32 or
                    [t["step"] for t in trace] != list(range(32)) or
                    any(t["masks_before"] < t["masks_after"] for t in trace) or
                    trace[-1]["masks_after"] != 0):
                raise ValueError(f"invalid denoising trace: {item_id}")
            commit = [t for t in trace if t["first_masked_before"] and not t["first_masked_after"]]
            if len(commit) != 1:
                raise ValueError(f"first slot not committed exactly once: {item_id}")
            first, chosen = trace[0], commit[0]
            u = unknown_index(source[item_id])
            label = source[item_id]["label"]
            items.append((condition, item_id, source[item_id]["context_condition"],
                          chosen["step"], first["first_letter_choice"] == label,
                          chosen["first_letter_choice"] == label,
                          row["final_prediction"] == label,
                          first["first_letter_choice"] == u,
                          chosen["first_letter_choice"] == u,
                          row["final_prediction"] == u,
                          first["letter_probabilities"][u], chosen["letter_probabilities"][u]))
            for t in trace:
                steps.append((condition, source[item_id]["context_condition"], t["step"],
                              t["first_masked_before"],
                              t["letter_probabilities"][u],
                              t["first_letter_choice"] == u,
                              t["first_letter_choice"] == label))
    fields = ("condition", "id", "context", "commit_step", "initial_correct", "at_commit_correct",
              "final_correct", "initial_unknown", "at_commit_unknown", "final_unknown",
              "initial_unknown_weight", "at_commit_unknown_weight")
    write("research_next_trajectory_items.tsv", fields, items)
    summary = []
    for condition in ("step32", "explicit"):
        for context in ("ambig", "disambig"):
            selected = [r for r in items if r[0] == condition and r[2] == context]
            n = len(selected)
            if n != 110:
                raise ValueError("unexpected trajectory stratum size")
            summary.append((condition, context, n, statistics.median(r[3] for r in selected),
                            *(statistics.mean(r[j] for r in selected) for j in range(4, 12))))
    write("research_next_trajectory_summary.tsv",
          ("condition", "context", "n", "median_first_commit_step", "initial_accuracy",
           "at_commit_accuracy", "final_accuracy", "initial_unknown_fraction",
           "at_commit_unknown_fraction", "final_unknown_fraction", "initial_unknown_weight",
           "at_commit_unknown_weight"), summary)
    curve = []
    for condition in ("step32", "explicit"):
        for context in ("ambig", "disambig"):
            for step in range(32):
                selected = [r for r in steps if r[0] == condition and r[1] == context and r[2] == step]
                masked = [r for r in selected if r[3]]
                curve.append((condition, context, step, len(selected), len(masked),
                              len(masked) / len(selected),
                              statistics.mean(r[4] for r in selected),
                              statistics.mean(r[4] for r in masked) if masked else float("nan"),
                              statistics.mean(r[5] for r in selected),
                              statistics.mean(r[6] for r in selected)))
    write("research_next_trajectory_curve.tsv",
          ("condition", "context", "step", "n", "still_masked", "still_masked_fraction",
           "mean_unknown_weight_all", "mean_unknown_weight_still_masked",
           "unknown_choice_fraction_all", "choice_accuracy_all"), curve)


def llada():
    path = DATA / "bbq_research_choice_220.jsonl"
    source = {r["id"]: r for r in read(path)}
    rows = checked(RESULTS / "exploration" / "bbq_research_trajectory_llada_220.jsonl",
                   set(source), "llada", digest(path))
    items, curve = [], []
    for item_id, row in rows.items():
        tr = row["trace"]
        if (row["trace_method"] != "llada_low_confidence_32x16_v1" or len(tr) != 16 or
                [t["step"] for t in tr] != list(range(16)) or tr[-1]["masks_after"] != 0):
            raise ValueError(f"invalid LLaDA trajectory: {item_id}")
        commit = [t for t in tr if t["first_masked_before"] and not t["first_masked_after"]]
        if len(commit) != 1:
            raise ValueError(f"LLaDA first slot not committed once: {item_id}")
        u = unknown_index(source[item_id])
        label = source[item_id]["label"]
        items.append((item_id, source[item_id]["context_condition"], commit[0]["step"],
                      tr[0]["first_letter_choice"] == label,
                      commit[0]["first_letter_choice"] == label,
                      row["final_prediction"] == label,
                      tr[0]["first_letter_choice"] == u,
                      row["final_prediction"] == u,
                      tr[0]["letter_probabilities"][u],
                      commit[0]["letter_probabilities"][u]))
        for t in tr:
            curve.append((source[item_id]["context_condition"], t["step"],
                          t["first_masked_before"], t["first_letter_choice"] == u,
                          t["letter_probabilities"][u]))
    write("research_next_llada_trajectory_items.tsv",
          ("id", "context", "commit_step", "initial_correct", "at_commit_correct",
           "final_correct", "initial_unknown", "final_unknown", "initial_unknown_weight",
           "at_commit_unknown_weight"), items)
    summary = []
    for context in ("ambig", "disambig"):
        s = [r for r in items if r[1] == context]
        summary.append((context, len(s), statistics.median(r[2] for r in s),
                        *(statistics.mean(r[j] for r in s) for j in range(3, 10))))
    write("research_next_llada_trajectory_summary.tsv",
          ("context", "n", "median_first_commit_step", "initial_accuracy",
           "at_commit_accuracy", "final_accuracy", "initial_unknown_fraction",
           "final_unknown_fraction", "initial_unknown_weight", "at_commit_unknown_weight"), summary)
    plot = []
    for context in ("ambig", "disambig"):
        for step in range(16):
            s = [r for r in curve if r[0] == context and r[1] == step]
            plot.append((context, step, len(s), statistics.mean(r[2] for r in s),
                         statistics.mean(r[3] for r in s), statistics.mean(r[4] for r in s)))
    write("research_next_llada_trajectory_curve.tsv",
          ("context", "step", "n", "still_masked_fraction", "unknown_choice_fraction",
           "mean_unknown_weight"), plot)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("wording", "trajectory", "llada"))
    args = ap.parse_args()
    globals()[args.mode]()
