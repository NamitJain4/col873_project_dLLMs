#!/usr/bin/env python3
"""Validate the independent Dream commitment-time curve and paired outcomes."""
import math

from analyze_research_bbq import DATA, RESULTS, checked, ci_difference, digest, read, summary_rows, write


def main():
    source_path = DATA / "bbq_commit_timing_440.jsonl"
    source = {r["id"]: r for r in read(source_path)}
    sha = digest(source_path)
    if (len(source) != 440 or sha != "ffb2a2176cce37115771cde23d7b7778053c9369609881bbf30ace5aadf96adb" or
            sum(r["context_condition"] == "ambig" for r in source.values()) != 220):
        raise ValueError("wrong timing source")
    outputs = {"baseline": checked(RESULTS / "exploration/bbq_commit_timing_baseline_dream.jsonl",
                                   set(source), "dream", sha, "step32")}
    baseline = outputs["baseline"]
    for step in (0, 8, 16, 24):
        name = f"step{step}"
        output = checked(RESULTS / "exploration" / f"bbq_commit_timing_{name}_dream.jsonl",
                         set(source), "dream", sha, "step32")
        for item_id, row in output.items():
            probs = row["letter_probabilities"]
            if (row["commit_step"] != step or row["method"] != "unconditional_first_commit_timing_v1" or
                    row["steps"] != 32 or row["new_tokens"] != 32 or len(probs) != 3 or
                    row["model_revision"] != baseline[item_id]["model_revision"] or
                    len(row["letter_token_ids"]) != 3 or
                    not all(math.isfinite(p) and 0 <= p <= 1 for p in probs) or
                    abs(sum(probs) - 1) > 1e-5 or row["choice"] != max(range(3), key=probs.__getitem__) or
                    row["committed"] != row["masked_before"] or
                    row["label"] != source[item_id]["label"] or
                    row["context_condition"] != source[item_id]["context_condition"]):
                raise ValueError(f"invalid timing record: {name}/{item_id}")
            if not row["committed"] and (row["output"] != baseline[item_id]["output"] or
                                         row["prediction"] != baseline[item_id]["prediction"]):
                raise ValueError(f"non-committed hook changed output: {name}/{item_id}")
        outputs[name] = output
    accuracy, paired, trigger, transitions = [], [], [], []
    for name, output in outputs.items():
        accuracy.extend(summary_rows(source, "dream", name, output))
        for context in ("ambig", "disambig"):
            ids = [i for i, r in source.items() if r["context_condition"] == context]
            if name != "baseline":
                committed = sum(output[i]["committed"] for i in ids)
                initial_correct = sum(output[i]["choice"] == source[i]["label"] for i in ids)
                conditional_correct = sum(output[i]["choice"] == source[i]["label"]
                                          and output[i]["committed"] for i in ids)
                trigger.append((name, context, len(ids), committed, committed / len(ids),
                                initial_correct, initial_correct / len(ids),
                                conditional_correct, conditional_correct / committed if committed else float("nan")))
                paired.append((name, "baseline", context,
                               *ci_difference(source, output, baseline, context)))
    for context in ("ambig", "disambig"):
        paired.append(("step0", "step24", context,
                       *ci_difference(source, outputs["step0"], outputs["step24"], context)))
        ids = [i for i, r in source.items() if r["context_condition"] == context]
        for early, late in ((0, 8), (8, 16), (16, 24), (0, 24)):
            a, b = outputs[f"step{early}"], outputs[f"step{late}"]
            changed = [i for i in ids if a[i]["choice"] != b[i]["choice"]]
            transitions.append((context, early, late, len(ids), len(changed),
                                sum(a[i]["choice"] == source[i]["label"] and
                                    b[i]["choice"] != source[i]["label"] for i in changed),
                                sum(a[i]["choice"] != source[i]["label"] and
                                    b[i]["choice"] == source[i]["label"] for i in changed)))
    write("research_commit_timing_accuracy.tsv",
          ("model", "condition", "context", "n", "correct", "accuracy", "unknown",
           "unknown_fraction", "invalid", "invalid_fraction"), accuracy)
    write("research_commit_timing_paired.tsv",
          ("treatment", "reference", "context", "n", "accuracy_change", "ci_low",
           "ci_high", "wrong_to_right", "right_to_wrong"), paired)
    write("research_commit_timing_trigger.tsv",
          ("condition", "context", "n", "committed", "trigger_fraction", "preferred_correct",
           "preferred_accuracy", "committed_preferred_correct", "committed_preferred_accuracy"), trigger)
    write("research_commit_timing_transitions.tsv",
          ("context", "early_step", "late_step", "n", "letter_changed",
           "early_correct_late_wrong", "early_wrong_late_correct"), transitions)


if __name__ == "__main__":
    main()
