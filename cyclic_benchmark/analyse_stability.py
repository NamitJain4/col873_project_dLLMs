"""Analyse Experiment 1 outputs: return-probability gain, restoration, residence, returns, repetition.

Usage: python analyse_stability.py --runs results/stability --out results/stability/summary
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

B = 10000


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def challenge_stats(rec):
    state, masks, repairs = rec["state"], rec["masks"], rec["repairs"]
    nonempty = [i for i, m in enumerate(masks) if m]
    exact = [repairs[i] == state for i in nonempty]
    restored = [np.mean([repairs[i][j] == state[j] for j in masks[i]]) for i in nonempty]
    return dict(n_masks=len(masks), n_empty=len(masks) - len(nonempty),
                return_prob=float(np.mean(exact)) if nonempty else np.nan,
                erased_restored=float(np.mean(restored)) if nonempty else np.nan,
                nfe=int(sum(rec["nfe"])))


def residence_runs(seq):
    runs, length = [], 1
    for a, b in zip(seq, seq[1:]):
        if a == b:
            length += 1
        else:
            runs.append(length)
            length = 1
    runs.append(length)
    return runs


def repeated_fraction(tokens):
    return 1 - len(set(tokens)) / len(tokens)


def max_ngram_repeat(tokens, n=3):
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return 0
    counts = defaultdict(int)
    for g in grams:
        counts[g] += 1
    return max(counts.values())


def trajectory_stats(rec):
    states = [rec["start"]] + rec["states"]  # cycle 0 = start
    keys = [tuple(s) for s in states]
    runs = residence_runs(keys)
    returns, seen = 0, {keys[0]}
    for t in range(1, len(keys)):
        if keys[t] != keys[t - 1] and keys[t] in seen:
            returns += 1
        seen.add(keys[t])
    agree = [np.mean([a == b for a, b in zip(s1[1:], s2[1:])]) for s1, s2 in zip(states, states[1:])]
    end = states[-1][1:]
    damaged = [i for i, m in enumerate(rec["masks"]) if m]
    return dict(
        empty_masks=len(rec["masks"]) - len(damaged),
        changed_cycles=sum(keys[t] != keys[t - 1] for t in range(1, len(keys))),
        distinct_states=len(set(keys)),
        final_residence=runs[-1], max_residence=max(runs), mean_residence=float(np.mean(runs)),
        returns_after_departure=returns,
        returned_to_start_after_leaving=next((keys[0] in keys[t:] for t in range(1, len(keys))
                                              if keys[t] != keys[0]), False),
        endpoint_is_start=keys[-1] == keys[0],
        token_agreement_last10=float(np.mean(agree[-10:])),
        start_overlap_endpoint=float(np.mean([a == b for a, b in zip(states[0][1:], end)])),
        repeated_token_frac_start=repeated_fraction(states[0][1:]),
        repeated_token_frac_end=repeated_fraction(end),
        max_trigram_repeat_end=max_ngram_repeat(end),
        nfe=int(sum(rec["nfe"])))


def bootstrap(values, rng, b=B):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, len(v), (b, len(v)))
    means = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True, help="directory holding <model>/ subdirectories")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["llada", "dream"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, decoded = [], []
    for model in args.models:
        d = args.runs / model
        if not (d / "challenges.jsonl").exists():
            continue
        starts = {(s["cohort"], s["id"]): s for s in json.loads((d / "starts.json").read_text())}
        ch = defaultdict(dict)
        for r in load_jsonl(d / "challenges.jsonl"):
            ch[(r["cohort"], r["id"], r["condition"])][r["which"]] = challenge_stats(r)
        from transformers import AutoTokenizer
        manifest = json.loads((d / "manifest.json").read_text())
        tok = AutoTokenizer.from_pretrained(manifest["repo"], revision=manifest["revision"], trust_remote_code=True)
        for t in load_jsonl(d / "trajectories.jsonl"):
            key = (t["cohort"], t["id"], t["condition"])
            s, e = ch[key]["start"], ch[key]["endpoint"]
            row = dict(model=model, cohort=t["cohort"], id=t["id"], condition=t["condition"], p=t["p"],
                       temperature=t["temperature"], length=len(t["start"]) - 1,
                       start_return=s["return_prob"], end_return=e["return_prob"],
                       gain=e["return_prob"] - s["return_prob"],
                       start_restored=s["erased_restored"], end_restored=e["erased_restored"],
                       restored_gain=e["erased_restored"] - s["erased_restored"],
                       challenge_empty=s["n_empty"], challenge_nfe=s["nfe"] + e["nfe"],
                       **trajectory_stats(t))
            rows.append(row)
            decoded.append(dict(model=model, cohort=t["cohort"], id=t["id"], condition=t["condition"],
                                start=tok.decode(t["start"][1:]), endpoint=tok.decode(t["states"][-1][1:]),
                                start_return=row["start_return"], end_return=row["end_return"],
                                final_residence=row["final_residence"]))
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "per_start.csv", index=False)
    with open(args.out / "decoded_examples.jsonl", "w") as f:
        for d_ in decoded:
            f.write(json.dumps(d_, ensure_ascii=False) + "\n")

    metrics = ["start_return", "end_return", "gain", "start_restored", "end_restored", "restored_gain",
               "final_residence", "max_residence", "returns_after_departure", "distinct_states",
               "token_agreement_last10", "start_overlap_endpoint", "repeated_token_frac_start",
               "repeated_token_frac_end", "max_trigram_repeat_end", "endpoint_is_start"]
    summary = []
    for (model, cohort, cond), g in df.groupby(["model", "cohort", "condition"]):
        rec = dict(model=model, cohort=cohort, condition=cond, p=g.p.iloc[0], n_starts=len(g),
                   empty_traj_masks=int(g.empty_masks.sum()), empty_challenge_masks=int(g.challenge_empty.sum()),
                   nfe_trajectories=int(g.nfe.sum()), nfe_challenges=int(g.challenge_nfe.sum()))
        for m in metrics:
            mean, lo, hi = bootstrap(g[m].astype(float), rng)
            rec[m] = mean
            if m in ("gain", "start_return", "end_return", "restored_gain"):
                rec[m + "_lo"], rec[m + "_hi"] = lo, hi
        summary.append(rec)
    summ = pd.DataFrame(summary)
    summ.to_csv(args.out / "summary.csv", index=False)

    # Paired cross-model comparison on the shared cohort.
    paired = []
    sh = df[df.cohort == "shared"]
    if set(args.models) <= set(sh.model.unique()) and len(args.models) == 2:
        a, b = args.models
        for cond, g in sh.groupby("condition"):
            w = g.pivot(index="id", columns="model", values="gain").dropna()
            diff = (w[a] - w[b]).values
            mean, lo, hi = bootstrap(diff, rng)
            paired.append(dict(condition=cond, n_pairs=len(w), contrast=f"{a}-{b}", gain_diff=mean,
                               lo=lo, hi=hi))
    pd.DataFrame(paired).to_csv(args.out / "paired_models_shared.csv", index=False)
    plot(df, summ, args.out)
    print(summ[["model", "cohort", "condition", "start_return", "end_return", "gain", "gain_lo", "gain_hi",
                "final_residence", "repeated_token_frac_end"]].to_string(index=False))
    if paired:
        print(pd.DataFrame(paired).to_string(index=False))


def plot(df, summ, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    greedy = summ[~summ.condition.str.contains("T1")]
    models = sorted(greedy.model.unique())
    cohorts = ["shared", "generated"]
    fig, axes = plt.subplots(len(models), 2, figsize=(10, 3.6 * len(models)), squeeze=False, sharey=True)
    for i, m in enumerate(models):
        for j, c in enumerate(cohorts):
            ax = axes[i][j]
            g = greedy[(greedy.model == m) & (greedy.cohort == c)].sort_values("p")
            if g.empty:
                continue
            for col, label, color in [("start_return", "start", "#4C78A8"), ("end_return", "endpoint (50 cycles)", "#E45756")]:
                ax.plot(g.p, g[col], "o-", color=color, label=label)
                ax.fill_between(g.p, g[col + "_lo"], g[col + "_hi"], color=color, alpha=0.15)
            per = df[(df.model == m) & (df.cohort == c) & (df.temperature == 0)]
            for _, r in per.iterrows():
                ax.plot([r.p, r.p], [r.start_return, r.end_return], color="grey", alpha=0.15, lw=0.8)
            st = summ[(summ.model == m) & (summ.cohort == c) & summ.condition.str.contains("T1")]
            if not st.empty:
                ax.plot([0.5], st.start_return, "s", mfc="none", color="#4C78A8", label="start, T=1")
                ax.plot([0.5], st.end_return, "s", mfc="none", color="#E45756", label="endpoint, T=1")
            ax.set_title(f"{m} — {c} cohort")
            ax.set_xlabel("mask probability p")
            ax.set_ylabel("P(exact return | nonempty mask)")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.3)
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "return_vs_rate.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
