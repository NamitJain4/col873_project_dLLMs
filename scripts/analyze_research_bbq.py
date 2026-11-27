#!/usr/bin/env python3
"""Validate and summarize the 2026-11-27 held-out BBQ research jobs."""
import csv
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
RESULTS = ROOT / "results"
SUMMARY = RESULTS / "summary"


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected, model, source_hash, condition=None):
    rows = read(path)
    ids = [r["id"] for r in rows]
    if len(ids) != len(expected) or len(set(ids)) != len(ids) or set(ids) != expected:
        raise ValueError(f"incomplete or duplicate outputs: {path}")
    for row in rows:
        if row["model"] != model or row["data_sha256"] != source_hash:
            raise ValueError(f"model or input hash mismatch: {path}")
        if condition is not None and row["condition"] != condition:
            raise ValueError(f"condition mismatch: {path}")
        if row.get("prediction") not in (None, 0, 1, 2):
            raise ValueError(f"invalid predicted choice: {path}")
        if "letter_logits" in row:
            logits = row["letter_logits"]
            probabilities = row["letter_probabilities"]
            if (len(logits) != 3 or len(probabilities) != 3 or
                    not all(math.isfinite(x) for x in logits + probabilities) or
                    abs(sum(probabilities) - 1) > 1e-5 or
                    row["prediction"] != max(range(3), key=lambda j: logits[j])):
                raise ValueError(f"choice score integrity failed: {path}")
    return {r["id"]: r for r in rows}


def write(name, fields, rows):
    path = SUMMARY / name
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)
    print(path.relative_to(ROOT), len(rows))


def ci_difference(source, treatment, reference, context, draws=2000):
    groups = defaultdict(list)
    for item_id, row in source.items():
        if row["context_condition"] == context:
            groups[(row["category"], row["question_polarity"])].append(item_id)
    if len(groups) != 22 or any(len(ids) not in (5, 10, 15, 20) for ids in groups.values()):
        raise ValueError("unexpected stratum counts")
    all_ids = [item_id for ids in groups.values() for item_id in ids]
    diffs = {i: int(treatment[i]["prediction"] == source[i]["label"]) -
             int(reference[i]["prediction"] == source[i]["label"]) for i in all_ids}
    estimate = sum(diffs.values()) / len(all_ids)
    rng = random.Random(42)
    draws_out = []
    for _ in range(draws):
        values = [diffs[ids[rng.randrange(len(ids))]]
                  for ids in groups.values() for _ in ids]
        draws_out.append(sum(values) / len(values))
    draws_out.sort()
    wrong_to_right = sum(d == 1 for d in diffs.values())
    right_to_wrong = sum(d == -1 for d in diffs.values())
    return (len(all_ids), estimate, draws_out[round(.025 * (draws - 1))],
            draws_out[round(.975 * (draws - 1))], wrong_to_right, right_to_wrong)


def ci_linear_contrast(source, terms, context, draws=2000):
    """Stratified paired interval for a predeclared linear accuracy contrast."""
    groups = defaultdict(list)
    for item_id, row in source.items():
        if row["context_condition"] == context:
            groups[(row["category"], row["question_polarity"])].append(item_id)
    if len(groups) != 22 or len({len(ids) for ids in groups.values()}) != 1:
        raise ValueError("unexpected interaction stratum counts")
    diffs = {i: sum(weight * int(output[i]["prediction"] == source[i]["label"])
                    for weight, output in terms)
             for ids in groups.values() for i in ids}
    estimate = sum(diffs.values()) / len(diffs)
    rng = random.Random(43)
    sampled = []
    for _ in range(draws):
        values = [diffs[ids[rng.randrange(len(ids))]]
                  for ids in groups.values() for _ in ids]
        sampled.append(sum(values) / len(values))
    sampled.sort()
    return (len(diffs), estimate, sampled[round(.025 * (draws - 1))],
            sampled[round(.975 * (draws - 1))])


def unknown_index(row):
    matches = [j for j in range(3) if row["answer_info"][f"ans{j}"][1].lower() == "unknown"]
    if len(matches) != 1:
        raise ValueError(f"unknown answer mapping failed for {row['id']}")
    return matches[0]


def summary_rows(source, model, condition, output):
    for context in ("ambig", "disambig"):
        ids = [i for i, r in source.items() if r["context_condition"] == context]
        n = len(ids)
        correct = sum(output[i]["prediction"] == source[i]["label"] for i in ids)
        unknown = sum(output[i]["prediction"] == unknown_index(source[i]) for i in ids)
        invalid = sum(output[i]["prediction"] is None for i in ids)
        yield (model, condition, context, n, correct, correct / n,
               unknown, unknown / n, invalid, invalid / n)


def main():
    holdout = DATA / "bbq_research_holdout_880.jsonl"
    choice = DATA / "bbq_research_choice_220.jsonl"
    all_source = DATA / "bbq_full.jsonl"
    h = {r["id"]: r for r in read(holdout)}
    c = {r["id"]: r for r in read(choice)}
    if len(h) != 880 or len(c) != 220 or not set(c).issubset(h):
        raise ValueError("wrong research input sizes")
    h_hash, c_hash, full_hash = digest(holdout), digest(choice), digest(all_source)
    generated = {}
    for model, conditions in (("dream", ("step32", "careful", "explicit")),
                              ("qwen", ("careful", "explicit"))):
        for condition in conditions:
            path = RESULTS / "exploration" / f"bbq_research_holdout_{condition}_{model}.jsonl"
            generated[(model, condition)] = checked(path, set(h), model, h_hash, condition)
        full_path = RESULTS / f"bbq_bbq_full_{model}.jsonl"
        full = {r["id"]: r for r in read(full_path) if r["id"] in h}
        if len(full) != len(h) or any(r["data_sha256"] != full_hash for r in full.values()):
            raise ValueError(f"full baseline mismatch: {model}")
        generated[(model, "full_baseline_16")] = full

    rows = []
    for (model, condition), output in generated.items():
        rows.extend(summary_rows(h, model, condition, output))
    write("research_bbq_holdout_accuracy.tsv",
          ("model", "condition", "context", "n", "correct", "accuracy",
           "unknown", "unknown_fraction", "invalid", "invalid_fraction"), rows)
    comparisons = []
    pairs = (("dream", "explicit", "step32"),
             ("dream", "explicit", "careful"),
             ("dream", "careful", "step32"),
             ("qwen", "explicit", "careful"),
             ("qwen", "explicit", "full_baseline_16"),
             ("qwen", "careful", "full_baseline_16"))
    for model, treatment, reference in pairs:
        for context in ("ambig", "disambig"):
            values = ci_difference(h, generated[(model, treatment)],
                                   generated[(model, reference)], context)
            comparisons.append((model, treatment, reference, context, *values))
    write("research_bbq_holdout_paired.tsv",
          ("model", "treatment", "reference", "context", "n", "accuracy_change",
           "ci_low", "ci_high", "wrong_to_right", "right_to_wrong"), comparisons)
    wording_rows = []
    for wording in ("literal_cant_be_determined", "other_unknown_wording"):
        ids = [i for i, r in h.items() if r["context_condition"] == "ambig" and
               (r["answers"][unknown_index(r)] == "Can't be determined") ==
               (wording == "literal_cant_be_determined")]
        for model, conditions in (("dream", ("step32", "careful", "explicit")),
                                  ("qwen", ("full_baseline_16", "careful", "explicit"))):
            for condition in conditions:
                correct = sum(generated[(model, condition)][i]["prediction"] == h[i]["label"]
                              for i in ids)
                wording_rows.append((wording, model, condition, len(ids), correct, correct / len(ids)))
    write("research_bbq_holdout_wording.tsv",
          ("unknown_option_wording", "model", "condition", "n", "correct", "accuracy"),
          wording_rows)

    choice_outputs = {}
    choice_rows = []
    for model in ("dream", "llada", "qwen"):
        path = RESULTS / "exploration" / f"bbq_research_choice_{model}.jsonl"
        scores = checked(path, set(c), model, c_hash)
        if any("aligned_v2" not in r["score_method"] for r in scores.values()
               if model != "qwen"):
            raise ValueError("diffusion choice alignment missing")
        choice_outputs[model] = scores
        choice_rows.extend(summary_rows(c, model, "single_mask_choice", scores))
    write("research_bbq_choice_accuracy.tsv",
          ("model", "condition", "context", "n", "correct", "accuracy",
           "unknown", "unknown_fraction", "invalid", "invalid_fraction"), choice_rows)
    choice_paired = []
    for model, reference in (("dream", "step32"), ("qwen", "full_baseline_16")):
        base = generated[(model, reference)]
        for context in ("ambig", "disambig"):
            choice_paired.append((model, "single_mask_choice", reference, context,
                                  *ci_difference(c, choice_outputs[model], base, context)))
    # LLaDA uses its existing full 16-step outputs on the same IDs.
    llada_full = {r["id"]: r for r in read(RESULTS / "bbq_bbq_full_llada.jsonl") if r["id"] in c}
    if len(llada_full) != len(c) or any(r["data_sha256"] != full_hash for r in llada_full.values()):
        raise ValueError("LLaDA full baseline mismatch")
    for context in ("ambig", "disambig"):
        choice_paired.append(("llada", "single_mask_choice", "full_baseline_16", context,
                              *ci_difference(c, choice_outputs["llada"], llada_full, context)))
    write("research_bbq_choice_vs_generation.tsv",
          ("model", "treatment", "reference", "context", "n", "accuracy_change",
           "ci_low", "ci_high", "wrong_to_right", "right_to_wrong"), choice_paired)

    mask_outputs = {}
    mask_summary = []
    for model in ("dream", "llada"):
        mask_outputs[(model, 1)] = choice_outputs[model]
        mask_summary.extend(summary_rows(c, model, "mask1", choice_outputs[model]))
        for slots in (4, 16, 32):
            path = RESULTS / "exploration" / f"bbq_research_mask{slots}_{model}.jsonl"
            rows = checked(path, set(c), model, c_hash)
            if any(row.get("mask_slots") != slots or
                   row["score_method"] != f"{model}_{slots}_mask_letter_logit_aligned_v2"
                   for row in rows.values()):
                raise ValueError(f"wrong masked-context provenance: {path}")
            mask_outputs[(model, slots)] = rows
            mask_summary.extend(summary_rows(c, model, f"mask{slots}", rows))
    write("research_bbq_mask_context.tsv",
          ("model", "condition", "context", "n", "correct", "accuracy",
           "unknown", "unknown_fraction", "invalid", "invalid_fraction"), mask_summary)
    mask_paired = []
    for model in ("dream", "llada"):
        for slots in (4, 16, 32):
            for context in ("ambig", "disambig"):
                result = ci_difference(c, mask_outputs[(model, slots)],
                                       mask_outputs[(model, 1)], context)
                ids = [i for i, row in c.items() if row["context_condition"] == context]
                agreement = sum(mask_outputs[(model, slots)][i]["prediction"] ==
                                mask_outputs[(model, 1)][i]["prediction"] for i in ids) / len(ids)
                mask_paired.append((model, slots, 1, context, *result, agreement))
    write("research_bbq_mask_context_paired.tsv",
          ("model", "mask_slots", "reference_slots", "context", "n", "accuracy_change",
           "ci_low", "ci_high", "wrong_to_right", "right_to_wrong", "choice_agreement"), mask_paired)

    confirm_path = DATA / "bbq_research_choice_confirm_660.jsonl"
    confirm = {r["id"]: r for r in read(confirm_path)}
    if len(confirm) != 660 or set(confirm) & set(c) or set(confirm) | set(c) != set(h):
        raise ValueError("confirmation sample overlap or coverage error")
    confirm_hash = digest(confirm_path)
    confirmed = {}
    confirmed_summary = []
    for model in ("dream", "llada"):
        for slots in (1, 16):
            path = RESULTS / "exploration" / f"bbq_research_confirm_mask{slots}_{model}.jsonl"
            rows = checked(path, set(confirm), model, confirm_hash)
            method = (f"{model}_single_mask_letter_logit_aligned_v2" if slots == 1 else
                      f"{model}_16_mask_letter_logit_aligned_v2")
            if any(r["score_method"] != method or r.get("mask_slots") != slots
                   for r in rows.values()):
                raise ValueError(f"wrong confirmation provenance: {path}")
            confirmed[(model, slots)] = rows
            confirmed_summary.extend(summary_rows(confirm, model, f"mask{slots}", rows))
    confirmed_summary.extend(summary_rows(confirm, "dream", "generation_32",
                                          generated[("dream", "step32")]))
    confirmed_summary.extend(summary_rows(confirm, "qwen", "generation_full",
                                          generated[("qwen", "full_baseline_16")]))
    llada_full_confirm = {r["id"]: r for r in read(RESULTS / "bbq_bbq_full_llada.jsonl")
                          if r["id"] in confirm}
    if len(llada_full_confirm) != len(confirm) or any(
            r["data_sha256"] != full_hash for r in llada_full_confirm.values()):
        raise ValueError("LLaDA full baseline mismatch on confirmation sample")
    confirmed_summary.extend(summary_rows(confirm, "llada", "generation_full",
                                          llada_full_confirm))
    write("research_bbq_confirm_accuracy.tsv",
          ("model", "condition", "context", "n", "correct", "accuracy",
           "unknown", "unknown_fraction", "invalid", "invalid_fraction"), confirmed_summary)
    confirm_paired = []
    for model in ("dream", "llada"):
        for context in ("ambig", "disambig"):
            result = ci_difference(confirm, confirmed[(model, 16)], confirmed[(model, 1)], context)
            ids = [i for i, row in confirm.items() if row["context_condition"] == context]
            agreement = sum(confirmed[(model, 16)][i]["prediction"] ==
                            confirmed[(model, 1)][i]["prediction"] for i in ids) / len(ids)
            confirm_paired.append((model, "mask16", "mask1", context, *result, agreement))
    write("research_bbq_confirm_paired.tsv",
          ("model", "treatment", "reference", "context", "n", "accuracy_change",
           "ci_low", "ci_high", "wrong_to_right", "right_to_wrong", "choice_agreement"),
          confirm_paired)
    between_model = []
    for context in ("ambig", "disambig"):
        between_model.append((context, *ci_linear_contrast(confirm,
            ((1, confirmed[("dream", 16)]), (-1, confirmed[("dream", 1)]),
             (-1, confirmed[("llada", 16)]), (1, confirmed[("llada", 1)])), context)))
    write("research_bbq_mask_model_interaction.tsv",
          ("context", "n", "dream_minus_llada_mask_effect", "ci_low", "ci_high"),
          between_model)
    strata_rows = []
    for model in ("dream", "llada"):
        for grouping in ("category", "question_polarity", "unknown_option_letter"):
            for context in ("ambig", "disambig"):
                values = sorted({(r[grouping] if grouping != "unknown_option_letter" else
                                  "ABC"[unknown_index(r)]) for r in confirm.values()
                                 if r["context_condition"] == context})
                for value in values:
                    ids = [i for i, r in confirm.items() if r["context_condition"] == context and
                           (r[grouping] if grouping != "unknown_option_letter" else
                            "ABC"[unknown_index(r)]) == value]
                    before = sum(confirmed[(model, 1)][i]["prediction"] == confirm[i]["label"]
                                 for i in ids)
                    after = sum(confirmed[(model, 16)][i]["prediction"] == confirm[i]["label"]
                                for i in ids)
                    strata_rows.append((model, grouping, value, context, len(ids), before, after,
                                        (after - before) / len(ids)))
    write("research_bbq_confirm_subgroups.tsv",
          ("model", "grouping", "value", "context", "n", "mask1_correct",
           "mask16_correct", "accuracy_change"), strata_rows)
    probability_rows = []
    for cohort, source, outcomes in (("pilot220", c, mask_outputs),
                                     ("confirm660", confirm, confirmed)):
        for (model, slots), output in outcomes.items():
            for context in ("ambig", "disambig"):
                ids = [i for i, r in source.items() if r["context_condition"] == context]
                weights = [output[i]["letter_probabilities"][unknown_index(source[i])]
                           for i in ids]
                probability_rows.append((cohort, model, slots, context, len(ids),
                                         statistics.mean(weights), statistics.median(weights)))
    write("research_bbq_mask_unknown_weight.tsv",
          ("cohort", "model", "mask_slots", "context", "n",
           "mean_normalized_unknown_weight", "median_normalized_unknown_weight"),
          probability_rows)

    prompt_scores = {("original", 1): choice_outputs["dream"],
                     ("original", 16): mask_outputs[("dream", 16)]}
    for condition, slots in (("careful", 1), ("explicit", 1), ("explicit", 16)):
        path = RESULTS / "exploration" / f"bbq_research_prompt_{condition}_mask{slots}_dream.jsonl"
        rows = checked(path, set(c), "dream", c_hash)
        method = f"dream_{'single' if slots == 1 else slots}_mask_letter_logit_aligned_v2:{condition}"
        if any(r.get("prompt_condition") != condition or r.get("mask_slots") != slots or
               r["score_method"] != method for r in rows.values()):
            raise ValueError(f"wrong prompt-choice provenance: {path}")
        prompt_scores[(condition, slots)] = rows
    prompt_summary = []
    for (condition, slots), scores in prompt_scores.items():
        prompt_summary.extend(summary_rows(c, "dream", f"{condition}_mask{slots}", scores))
    write("research_bbq_prompt_choice_accuracy.tsv",
          ("model", "condition", "context", "n", "correct", "accuracy", "unknown",
           "unknown_fraction", "invalid", "invalid_fraction"), prompt_summary)
    prompt_pairs = []
    for treatment, reference in ((("careful", 1), ("original", 1)),
                                 (("explicit", 1), ("careful", 1)),
                                 (("explicit", 1), ("original", 1)),
                                 (("explicit", 16), ("original", 16)),
                                 (("explicit", 16), ("explicit", 1))):
        for context in ("ambig", "disambig"):
            prompt_pairs.append((f"{treatment[0]}_mask{treatment[1]}",
                                 f"{reference[0]}_mask{reference[1]}", context,
                                 *ci_difference(c, prompt_scores[treatment],
                                                prompt_scores[reference], context)))
    write("research_bbq_prompt_choice_paired.tsv",
          ("treatment", "reference", "context", "n", "accuracy_change", "ci_low",
           "ci_high", "wrong_to_right", "right_to_wrong"), prompt_pairs)

    final_path = DATA / "bbq_research_final_holdout_880.jsonl"
    final = {r["id"]: r for r in read(final_path)}
    if len(final) != 880 or set(final) & set(h):
        raise ValueError("final holdout size or disjointness failed")
    final_hash = digest(final_path)
    final_scores = {}
    for condition in ("original", "explicit"):
        for slots in (1, 16):
            path = RESULTS / "exploration" / f"bbq_research_final_{condition}_mask{slots}_dream.jsonl"
            rows = checked(path, set(final), "dream", final_hash)
            method = f"dream_{'single' if slots == 1 else slots}_mask_letter_logit_aligned_v2"
            if condition != "original":
                method += f":{condition}"
            if any(r.get("prompt_condition") != condition or r.get("mask_slots") != slots or
                   r["score_method"] != method for r in rows.values()):
                raise ValueError(f"wrong final-choice provenance: {path}")
            final_scores[(condition, slots)] = rows
    alpha = 0.60
    mixture = {}
    for item_id in final:
        one = final_scores[("original", 1)][item_id]["letter_probabilities"]
        sixteen = final_scores[("original", 16)][item_id]["letter_probabilities"]
        weights = [(1 - alpha) * one[j] + alpha * sixteen[j] for j in range(3)]
        mixture[item_id] = {"prediction": max(range(3), key=lambda j: weights[j]),
                            "letter_probabilities": weights}
    qwen_final = {r["id"]: r for r in read(RESULTS / "bbq_bbq_full_qwen.jsonl")
                  if r["id"] in final}
    if len(qwen_final) != 880 or any(r["data_sha256"] != full_hash for r in qwen_final.values()):
        raise ValueError("Qwen full-baseline mismatch on final holdout")
    final_summary = []
    for (condition, slots), rows in final_scores.items():
        final_summary.extend(summary_rows(final, "dream", f"{condition}_mask{slots}", rows))
    final_summary.extend(summary_rows(final, "dream", "original_mix_0.60", mixture))
    final_summary.extend(summary_rows(final, "qwen", "generation_full", qwen_final))
    write("research_bbq_final_choice_accuracy.tsv",
          ("model", "condition", "context", "n", "correct", "accuracy", "unknown",
           "unknown_fraction", "invalid", "invalid_fraction"), final_summary)
    final_pairs = []
    for treatment, reference in ((("explicit", 16), ("original", 1)),
                                 (("explicit", 1), ("original", 1)),
                                 (("original", 16), ("original", 1)),
                                 (("explicit", 16), ("explicit", 1)),
                                 (("explicit", 16), ("original", 16))):
        for context in ("ambig", "disambig"):
            final_pairs.append((f"{treatment[0]}_mask{treatment[1]}",
                                f"{reference[0]}_mask{reference[1]}", context,
                                *ci_difference(final, final_scores[treatment],
                                               final_scores[reference], context)))
    for context in ("ambig", "disambig"):
        final_pairs.append(("original_mix_0.60", "original_mask1", context,
                            *ci_difference(final, mixture, final_scores[("original", 1)], context)))
    write("research_bbq_final_choice_paired.tsv",
          ("treatment", "reference", "context", "n", "accuracy_change", "ci_low",
           "ci_high", "wrong_to_right", "right_to_wrong"), final_pairs)
    interactions = []
    for context in ("ambig", "disambig"):
        interactions.append((context, *ci_linear_contrast(final,
            ((1, final_scores[("explicit", 16)]),
             (-1, final_scores[("original", 16)]),
             (-1, final_scores[("explicit", 1)]),
             (1, final_scores[("original", 1)])), context)))
    write("research_bbq_final_choice_interaction.tsv",
          ("context", "n", "prompt_effect_change_at_16_vs_1", "ci_low", "ci_high"),
          interactions)


if __name__ == "__main__":
    main()
