#!/usr/bin/env python3
"""Validate paired natural/rotated BBQ outputs and the fixed Dream anchor."""
import random
from collections import defaultdict

from analyze_research_bbq import DATA, RESULTS, checked, ci_difference, digest, read, summary_rows, write


def interval(source, deltas, context, draws=3000):
    groups = defaultdict(list)
    for item_id, row in source.items():
        if row["context_condition"] == context:
            groups[(row["category"], row["question_polarity"])].append(item_id)
    if len(groups) != 22 or any(len(ids) != 20 for ids in groups.values()):
        raise ValueError("wrong option-order stratum sizes")
    n = sum(map(len, groups.values()))
    rng = random.Random(42)
    sampled = []
    for _ in range(draws):
        sampled.append(sum(deltas[ids[rng.randrange(len(ids))]]
                           for ids in groups.values() for _ in ids) / n)
    sampled.sort()
    return (n, sum(deltas[i] for ids in groups.values() for i in ids) / n,
            sampled[round(.025 * (draws - 1))],
            sampled[round(.975 * (draws - 1))])


def main():
    source = {}
    output = {}
    for order in ("natural", "rotated"):
        path = DATA / f"bbq_option_order_{order}_880.jsonl"
        source[order] = {r["id"]: r for r in read(path)}
        sha = digest(path)
        if len(source[order]) != 880:
            raise ValueError("wrong source count")
        for method in ("baseline", "anchor"):
            outfile = RESULTS / "exploration" / f"bbq_option_order_{order}_{method}_dream.jsonl"
            output[(order, method)] = checked(outfile, set(source[order]), "dream", sha, "step32")
    natural, rotated = source["natural"], source["rotated"]
    if set(natural) != set(rotated):
        raise ValueError("paired source IDs differ")
    for item_id, row in rotated.items():
        old = natural[item_id]
        mapping = row["option_permutation_new_to_old"]
        if (sorted(mapping) != [0, 1, 2] or mapping == [0, 1, 2] or
                row["original_label"] != old["label"] or
                row["label"] != mapping.index(old["label"]) or
                row["answers"] != [old["answers"][j] for j in mapping] or
                row["context"] != old["context"] or row["question"] != old["question"]):
            raise ValueError(f"incorrect option rotation: {item_id}")
    for order in ("natural", "rotated"):
        base, anchor = output[(order, "baseline")], output[(order, "anchor")]
        for item_id in source[order]:
            a, b = anchor[item_id], base[item_id]
            if (a["method"] != "selective_first_commit_v1" or a["threshold"] != 0.60 or
                    a["steps"] != 32 or len(a["initial_letter_probabilities"]) != 3 or
                    a["anchored"] != (a["initial_confidence"] >= 0.60) or
                    (not a["anchored"] and
                     (a["output"] != b["output"] or a["prediction"] != b["prediction"]))):
                raise ValueError(f"anchor rule/no-op mismatch: {order}/{item_id}")
    summary = []
    paired = []
    interaction = []
    for order in ("natural", "rotated"):
        for method in ("baseline", "anchor"):
            summary.extend((order, *r) for r in summary_rows(
                source[order], "dream", method, output[(order, method)]))
        for context in ("ambig", "disambig"):
            paired.append((order, "anchor", "baseline", context,
                           *ci_difference(source[order], output[(order, "anchor")],
                                          output[(order, "baseline")], context)))
    for context in ("ambig", "disambig"):
        for method in ("baseline", "anchor"):
            deltas = {i: int(output[("rotated", method)][i]["prediction"] == rotated[i]["label"])
                      - int(output[("natural", method)][i]["prediction"] == natural[i]["label"])
                      for i in natural}
            interaction.append(("rotated_minus_natural", method, context,
                                *interval(natural, deltas, context)))
        deltas = {i: int(output[("rotated", "anchor")][i]["prediction"] == rotated[i]["label"])
                  - int(output[("rotated", "baseline")][i]["prediction"] == rotated[i]["label"])
                  - int(output[("natural", "anchor")][i]["prediction"] == natural[i]["label"])
                  + int(output[("natural", "baseline")][i]["prediction"] == natural[i]["label"])
                  for i in natural}
        interaction.append(("anchor_gain_rotated_minus_natural", "interaction", context,
                            *interval(natural, deltas, context)))
    write("research_option_order_accuracy.tsv",
          ("order", "model", "condition", "context", "n", "correct", "accuracy", "unknown",
           "unknown_fraction", "invalid", "invalid_fraction"), summary)
    write("research_option_order_paired.tsv",
          ("order", "treatment", "reference", "context", "n", "accuracy_change",
           "ci_low", "ci_high", "wrong_to_right", "right_to_wrong"), paired)
    write("research_option_order_interaction.tsv",
          ("contrast", "condition", "context", "n", "accuracy_change", "ci_low", "ci_high"),
          interaction)


if __name__ == "__main__":
    main()
