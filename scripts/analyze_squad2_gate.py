#!/usr/bin/env python3
"""Validate and analyze paired SQuAD 2.0 answerability-gate studies."""
import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

from eval_squad2_evidence import score
from dllm_eval.models import MODELS

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/summary"
SOURCE_SHA = "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002"
DEV_SOURCE_SHA = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
COHORT_SHA = {"pilot": "99d10327857c043b47dfe80ea4a5e311e402aa53d72e5f563903b213832f1be7",
              "confirm": "fdb0c6aee990e0e1015121ba6a961b364a295ba37ff76fede59911d0bd37f69d",
              "devtransfer": "63c91b4b0f548000d6b728ae02feaddd7f76280221cb3618bc4231128079bbc0"}


def read(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x]


def write(name, fields, rows):
    path = SUMMARY / name
    with path.open("w", newline="") as handle:
        out = csv.writer(handle, delimiter="\t", lineterminator="\n")
        out.writerow(fields)
        out.writerows(rows)
    print(path.relative_to(ROOT), len(rows))


def interval(source, treatment, reference, impossible, metric, draws=3000):
    ids = [i for i, s in source.items() if s["is_impossible"] == impossible]
    diffs = [treatment[i][metric] - reference[i][metric] for i in ids]
    n = len(ids)
    rng = random.Random(42)
    samples = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n
                     for _ in range(draws))
    return (n, sum(diffs)/n, samples[round(.025*(draws-1))],
            samples[round(.975*(draws-1))])


def cluster_interval(source, treatment, reference, impossible, metric, draws=2000):
    """Resample articles, carrying all their questions, for a dependency check."""
    groups = {}
    for item_id, row in source.items():
        if row["is_impossible"] == impossible:
            groups.setdefault(row["title"], []).append(item_id)
    titles = sorted(groups)
    rng = random.Random(43)
    boot = []
    for _ in range(draws):
        sampled = [i for _ in titles for i in groups[titles[rng.randrange(len(titles))]]]
        boot.append(sum(treatment[i][metric]-reference[i][metric] for i in sampled) / len(sampled))
    boot.sort()
    return boot[round(.025*(draws-1))], boot[round(.975*(draws-1))], len(titles)


def checked(path, source, sha, model, kind, slots=None, mapping="standard", source_sha=SOURCE_SHA):
    rows = read(path)
    output = {r["id"]: r for r in rows}
    if len(rows) != len(source) or len(output) != len(source) or set(output) != set(source):
        raise ValueError(f"incomplete/duplicate output: {path}")
    for item_id, r in output.items():
        s = source[item_id]
        if (r["model"] != model or r["model_revision"] != MODELS[model][2] or
                r["data_sha256"] != sha or r["source_sha256"] != source_sha or
                r["title"] != s["title"] or r["is_impossible"] != s["is_impossible"]):
            raise ValueError(f"wrong provenance: {path}/{item_id}")
        if kind == "neutral":
            em, f1, unknown = score(r["response"], s)
            if (r["condition"] != "neutral" or r["answers"] != s["answers"] or
                    r["new_tokens"] != 32 or r["steps"] != 32 or
                    r["truncate_eos"] is not True or
                    abs(r["exact_match"]-em) > 1e-9 or abs(r["token_f1"]-f1) > 1e-9 or
                    r["no_answer"] != unknown):
                raise ValueError(f"wrong neutral score: {path}/{item_id}")
        else:
            weights = r["letter_weights"]
            logits = r["letter_logits"]
            expected_method = f"squad2_answerability_ab_v1:{MODELS[model][1]}:mask{slots}"
            if mapping == "reversed":
                expected_method += ":reversed"
            predicted_unanswerable = r["choice"] == ("B" if mapping == "standard" else "A")
            if (r["score_method"] != expected_method or r["mask_slots"] != slots or
                    r.get("mapping", "standard") != mapping or
                    r["choice"] not in ("A", "B") or len(weights) != 2 or
                    len(logits) != 2 or not all(math.isfinite(x) for x in logits+weights) or
                    abs(sum(weights)-1) > 1e-5 or
                    r["choice"] != "AB"[max(range(2), key=logits.__getitem__)] or
                    r.get("predicted_unanswerable", predicted_unanswerable) != predicted_unanswerable or
                    r["answerability_correct"] != (predicted_unanswerable == s["is_impossible"])):
                raise ValueError(f"wrong gate score: {path}/{item_id}")
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=("pilot", "confirm", "devtransfer"), required=True)
    ap.add_argument("--dream-mask", type=int, choices=(1, 32),
                    help="Required for confirm; chosen by the frozen pilot rule")
    args = ap.parse_args()
    if args.cohort != "pilot" and args.dream_mask is None:
        ap.error("confirmation requires --dream-mask")
    n = 200 if args.cohort == "pilot" else 1000
    source_path = (ROOT / "data/processed/squad2_evidence_confirm_1000.jsonl" if
                   args.cohort == "devtransfer" else
                   ROOT / "data/processed" / f"squad2_gate_{args.cohort}_{n}.jsonl")
    sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    source = {r["id"]: r for r in read(source_path)}
    source_sha = DEV_SOURCE_SHA if args.cohort == "devtransfer" else SOURCE_SHA
    if (sha != COHORT_SHA[args.cohort] or len(source) != n or
            sum(s["is_impossible"] for s in source.values()) != n//2 or
            any(s["source_sha256"] != source_sha for s in source.values())):
        raise ValueError("wrong source")
    titles = {s["title"] for s in source.values()}
    if args.cohort == "confirm":
        pilot = read(ROOT / "data/processed/squad2_gate_pilot_200.jsonl")
        if titles & {r["title"] for r in pilot}:
            raise ValueError("train pilot/confirm article overlap")
    elif args.cohort == "devtransfer":
        train_titles = {r["title"] for name in ("pilot_200", "confirm_1000")
                        for r in read(ROOT / "data/processed" / f"squad2_gate_{name}.jsonl")}
        old_pilot_titles = {r["title"] for r in read(
            ROOT / "data/processed/squad2_evidence_pilot_200.jsonl")}
        if titles & (train_titles | old_pilot_titles):
            raise ValueError("development transfer articles overlap prior studies")
    settings = [("dream", 1), ("dream", 32), ("qwen", 1)] if args.cohort == "pilot" else [
        ("dream", args.dream_mask), ("qwen", 1)]
    results, paired, decision, overlap, scorebook = [], [], [], [], {}
    for model in ("dream", "qwen"):
        base_path = ROOT / "results/exploration" / f"squad2_gate_{args.cohort}_{model}_neutral.jsonl"
        base = checked(base_path, source, sha, model, "neutral", source_sha=source_sha)
        base_scores = {i: {"exact_match": base[i]["exact_match"],
                           "token_f1": base[i]["token_f1"],
                           "no_answer": float(base[i]["no_answer"])} for i in source}
        scorebook[(model, "neutral")] = base_scores
        for impossible in (False, True):
            ids = [i for i, s in source.items() if s["is_impossible"] == impossible]
            results.append((model, "neutral", "unanswerable" if impossible else "answerable",
                            len(ids), sum(base_scores[i]["exact_match"] for i in ids)/len(ids),
                            sum(base_scores[i]["token_f1"] for i in ids)/len(ids),
                            sum(base_scores[i]["no_answer"] for i in ids)/len(ids), "NA"))
        for this_model, slots in settings:
            if this_model != model:
                continue
            arm = f"mask{slots}"
            gate_path = ROOT / "results/exploration" / f"squad2_gate_{args.cohort}_{model}_{arm}.jsonl"
            gate = checked(gate_path, source, sha, model, "gate", slots, source_sha=source_sha)
            combined = {}
            for i, s in source.items():
                response = "UNANSWERABLE" if gate[i]["choice"] == "B" else base[i]["response"]
                em, f1, unknown = score(response, s)
                combined[i] = {"exact_match": em, "token_f1": f1, "no_answer": float(unknown)}
            scorebook[(model, arm)] = combined
            ans_ids = [i for i, s in source.items() if not s["is_impossible"]]
            un_ids = [i for i, s in source.items() if s["is_impossible"]]
            false_gate = [i for i in ans_ids if gate[i]["choice"] == "B"]
            true_gate = [i for i in un_ids if gate[i]["choice"] == "B"]
            overlap.append((model, arm, len(ans_ids), len(un_ids), len(false_gate),
                            sum(base[i]["exact_match"] for i in false_gate),
                            sum(base[i]["token_f1"] for i in false_gate),
                            len(true_gate),
                            sum(base[i]["no_answer"] for i in true_gate),
                            sum(not base[i]["no_answer"] for i in true_gate)))
            for impossible in (False, True):
                ids = [i for i, s in source.items() if s["is_impossible"] == impossible]
                cx = "unanswerable" if impossible else "answerable"
                results.append((model, arm, cx, len(ids),
                                sum(combined[i]["exact_match"] for i in ids)/len(ids),
                                sum(combined[i]["token_f1"] for i in ids)/len(ids),
                                sum(combined[i]["no_answer"] for i in ids)/len(ids),
                                sum(gate[i]["choice"] == "B" for i in ids)/len(ids)))
                for metric in ("exact_match", "token_f1", "no_answer"):
                    paired.append((model, arm, cx, metric,
                                   *interval(source, combined, base_scores, impossible, metric),
                                   *cluster_interval(source, combined, base_scores, impossible, metric)))
            if model == "dream" and args.cohort == "pilot":
                un_ids = [i for i, s in source.items() if s["is_impossible"]]
                ans_ids = [i for i, s in source.items() if not s["is_impossible"]]
                gain = sum(combined[i]["exact_match"]-base_scores[i]["exact_match"]
                           for i in un_ids)/len(un_ids)
                f1_loss = sum(base_scores[i]["token_f1"]-combined[i]["token_f1"]
                              for i in ans_ids)/len(ans_ids)
                false_b = sum(gate[i]["choice"] == "B" for i in ans_ids)/len(ans_ids)
                decision.append((arm, gain, f1_loss, false_b,
                                 gain >= .10 and f1_loss <= .05 and false_b <= .10))
    write(f"research_squad2_gate_{args.cohort}_accuracy.tsv",
          ("model", "arm", "context", "n", "exact_match", "token_f1",
           "no_answer_fraction", "gate_b_fraction"), results)
    write(f"research_squad2_gate_{args.cohort}_paired.tsv",
          ("model", "arm", "context", "metric", "n", "change", "ci_low", "ci_high",
           "article_ci_low", "article_ci_high", "articles"), paired)
    write(f"research_squad2_gate_{args.cohort}_error_overlap.tsv",
          ("model", "arm", "answerable_n", "unanswerable_n", "false_gate_count",
           "false_gate_baseline_exact", "false_gate_baseline_f1_sum", "true_gate_count",
           "true_gate_already_abstained", "true_gate_newly_abstained"), overlap)
    interaction = []
    for impossible in (False, True):
        for metric in ("exact_match", "token_f1", "no_answer"):
            dream_change = {i: {metric: scorebook[("dream", "mask1")][i][metric] -
                                      scorebook[("dream", "neutral")][i][metric]} for i in source}
            qwen_change = {i: {metric: scorebook[("qwen", "mask1")][i][metric] -
                                     scorebook[("qwen", "neutral")][i][metric]} for i in source}
            interaction.append(("dream_minus_qwen_gate_effect",
                                "unanswerable" if impossible else "answerable", metric,
                                *interval(source, dream_change, qwen_change, impossible, metric),
                                *cluster_interval(source, dream_change, qwen_change, impossible, metric)))
    write(f"research_squad2_gate_{args.cohort}_interaction.tsv",
          ("contrast", "context", "metric", "n", "difference_in_changes",
           "ci_low", "ci_high", "article_ci_low", "article_ci_high", "articles"), interaction)
    if args.cohort == "pilot":
        passing = [r for r in decision if r[4]]
        selected = sorted(passing, key=lambda r: (-r[1], r[2], r[0]))[0][0] if passing else "none"
        write("research_squad2_gate_pilot_decision.tsv",
              ("arm", "unanswerable_gain", "answerable_f1_loss", "false_b_fraction",
               "passes_gate", "selected"),
              [(*r, r[0] == selected) for r in decision])
        print("selected", selected)


if __name__ == "__main__":
    main()
