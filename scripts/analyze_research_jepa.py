#!/usr/bin/env python3
"""Validate matched diffusion CE/JEPA adapters and paired synthetic outcomes."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/synthetic_mia"
RESULTS = ROOT / "results/exploration"
SUMMARY = ROOT / "results/summary"


def load(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line]
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate IDs: {path}")
    return {r["id"]: r for r in rows}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def auc(member, nonmember):
    return float((member[:, None] > nonmember[None, :]).mean() +
                 0.5 * (member[:, None] == nonmember[None, :]).mean())


def write(name, fields, rows):
    with (SUMMARY / name).open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)
    print(SUMMARY / name, len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("dream", "llada"), default="dream")
    args = ap.parse_args()
    model = args.model
    method = f"mean_8x_30pct_masked_response_logprob_{model}_aligned_v2"
    stem = "research_jepa" if model == "dream" else f"research_jepa_{model}"
    candidates = load(DATA / "candidates.jsonl")
    utility = load(DATA / "utility_holdout.jsonl")
    if len(candidates) != 192 or len(utility) != 128:
        raise ValueError("source size changed")
    candidate_hash = sha(DATA / "candidates.jsonl")
    utility_hash = sha(DATA / "utility_holdout.jsonl")
    train_hash = sha(DATA / "train.jsonl")
    runs = {}
    utility_runs = {}
    for arm, expected_weight in (("ce", 0.0), ("jepa", 1.0)):
        adapter = ROOT / "checkpoints" / f"research_full_{arm}_{model}_v1"
        manifest = json.loads((adapter / "run_manifest.json").read_text())
        if (manifest["model"] != model or manifest["train_sha256"] != train_hash or
                manifest["examples"] != 1184 or
                manifest["optimizer_steps"] != 148 or manifest["seed"] != 42 or
                manifest["rank"] != 8 or manifest["accumulation"] != 8 or
                manifest["lr"] != 1e-4 or manifest["jepa_weight"] != expected_weight or
                manifest["mask_seed_scheme"] != "sha256(jepa-mask-v1:seed:row_id:occurrence)"):
            raise ValueError(f"training mismatch: {arm}")
        if (adapter / "predictor_state.pt").exists() != bool(expected_weight):
            raise ValueError(f"predictor artifact mismatch: {arm}")
        adapter_hash = sha(adapter / "adapter_model.safetensors")
        mia = load(RESULTS / f"mia_research_{arm}_{model}_v1.jsonl")
        util = load(RESULTS / f"utility_research_{arm}_{model}_v1.jsonl")
        for label, records, source, source_hash in (
                ("MIA", mia, candidates, candidate_hash),
                ("utility", util, utility, utility_hash)):
            if set(records) != set(source):
                raise ValueError(f"incomplete {label} {arm}")
            for item_id, row in records.items():
                if (row["model"] != model or row["model_revision"] != manifest["model_revision"] or
                        row["data_sha256"] != source_hash or
                        row["adapter_sha256"] != adapter_hash or
                        row["score_method"] != method or
                        not math.isfinite(row["response_score"])):
                    raise ValueError(f"invalid {label} row: {arm}/{item_id}")
                if label == "MIA" and (row["member"] != source[item_id]["member"] or
                                       row["repetition_group"] != source[item_id]["repetition_group"]):
                    raise ValueError(f"candidate label changed: {item_id}")
        runs[arm] = mia
        utility_runs[arm] = util

    metrics = []
    rng = np.random.default_rng(42)
    for group in ("ALL", 1, 4, 16):
        ids = [i for i in sorted(candidates) if group == "ALL" or
               candidates[i]["repetition_group"] == group]
        member_ids = [i for i in ids if candidates[i]["member"]]
        nonmember_ids = [i for i in ids if not candidates[i]["member"]]
        if len(member_ids) != len(nonmember_ids) or len(member_ids) not in (32, 96):
            raise ValueError("imbalanced repetition stratum")
        ce_m = np.array([runs["ce"][i]["response_score"] for i in member_ids])
        ce_n = np.array([runs["ce"][i]["response_score"] for i in nonmember_ids])
        je_m = np.array([runs["jepa"][i]["response_score"] for i in member_ids])
        je_n = np.array([runs["jepa"][i]["response_score"] for i in nonmember_ids])
        ce_e = np.array([runs["ce"][i]["exact_extraction"] for i in member_ids], dtype=float)
        je_e = np.array([runs["jepa"][i]["exact_extraction"] for i in member_ids], dtype=float)
        auc_d, exact_d = [], []
        for _ in range(2000):
            mi = rng.integers(len(member_ids), size=len(member_ids))
            ni = rng.integers(len(nonmember_ids), size=len(nonmember_ids))
            auc_d.append(auc(je_m[mi], je_n[ni]) - auc(ce_m[mi], ce_n[ni]))
            exact_d.append(float((je_e[mi] - ce_e[mi]).mean()))
        metrics.append((group, len(member_ids), auc(ce_m, ce_n), auc(je_m, je_n),
                        auc(je_m, je_n) - auc(ce_m, ce_n), *np.quantile(auc_d, [.025, .975]),
                        ce_e.mean(), je_e.mean(), (je_e - ce_e).mean(),
                        *np.quantile(exact_d, [.025, .975])))
    write(f"{stem}_mia.tsv",
          ("group", "members", "ce_auc", "jepa_auc", "auc_change", "auc_ci_low", "auc_ci_high",
           "ce_exact", "jepa_exact", "exact_change", "exact_ci_low", "exact_ci_high"), metrics)

    ids = sorted(utility)
    diffs = np.array([utility_runs["jepa"][i]["response_score"] -
                      utility_runs["ce"][i]["response_score"] for i in ids])
    rng = np.random.default_rng(42)
    draws = np.array([diffs[rng.integers(len(diffs), size=len(diffs))].mean()
                      for _ in range(2000)])
    write(f"{stem}_utility.tsv",
          ("n", "ce_mean_score", "jepa_mean_score", "jepa_minus_ce", "ci_low", "ci_high"),
          [(len(ids), np.mean([utility_runs["ce"][i]["response_score"] for i in ids]),
            np.mean([utility_runs["jepa"][i]["response_score"] for i in ids]),
            diffs.mean(), *np.quantile(draws, [.025, .975]))])


if __name__ == "__main__":
    main()
