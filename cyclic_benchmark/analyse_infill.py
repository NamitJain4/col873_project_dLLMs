"""Experiment 2 analysis: post-minus-pre change for exposed codes vs the same change for withheld twins.

Usage: python analyse_infill.py --pre results/infill/llada/base.jsonl \
           --post results/infill/llada/full-step-01049.jsonl --out results/infill/llada/summary_full
Bootstrap resamples pairs. Positive 'exposed_minus_withheld' = training moved exposed codes more.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["mean_code_logprob", "stochastic_exact", "greedy_exact", "greedy_token_acc", "stochastic_token_acc"]


def load(path):
    df = pd.read_json(path, lines=True)
    df["greedy_exact"] = df.greedy_exact.astype(float)
    return df


def boot_pairs(values_by_pair, rng, b=10000):
    v = np.asarray(values_by_pair, float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, len(v), (b, len(v)))
    m = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", type=Path, required=True)
    ap.add_argument("--post", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pre, post = load(args.pre), load(args.post)
    key = ["record_id", "rate"]
    m = post.merge(pre[key + METRICS], on=key, suffixes=("_post", "_pre"))
    for k in METRICS:
        m[k + "_delta"] = m[k + "_post"] - m[k + "_pre"]
    m.to_csv(args.out / "per_record.csv", index=False)
    rng = np.random.default_rng(0)
    rows = []
    for (rate, exposure), g in m.groupby(["rate", "exposure"]):
        for k in METRICS:
            w = g.pivot(index="pair_id", columns="exposed", values=k + "_delta").dropna()
            w_post = g.pivot(index="pair_id", columns="exposed", values=k + "_post").dropna()
            w_pre = g.pivot(index="pair_id", columns="exposed", values=k + "_pre").dropna()
            diff = (w[True] - w[False]).values
            mean, lo, hi = boot_pairs(diff, rng)
            rows.append(dict(rate=rate, exposure=exposure, metric=k, n_pairs=len(w),
                             exposed_pre=w_pre[True].mean(), withheld_pre=w_pre[False].mean(),
                             exposed_post=w_post[True].mean(), withheld_post=w_post[False].mean(),
                             exposed_delta=w[True].mean(), withheld_delta=w[False].mean(),
                             exposed_minus_withheld=mean, lo=lo, hi=hi))
    s = pd.DataFrame(rows)
    s.to_csv(args.out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    for k in ["mean_code_logprob", "stochastic_exact", "greedy_exact"]:
        print(f"\n== {k}")
        print(s[s.metric == k].drop(columns="metric").round(4).to_string(index=False))
    plot(s, args.out, json.loads(args.post.with_suffix(".meta.json").read_text())["label"])


def plot(s, out, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, k, title in [(axes[0], "mean_code_logprob", "Δ mean log p(code token)"),
                         (axes[1], "stochastic_exact", "Δ exact code recovery (T=1)")]:
        for rate, color in zip(sorted(s.rate.unique()), ["#4C78A8", "#F58518", "#E45756"]):
            g = s[(s.metric == k) & (s.rate == rate)].sort_values("exposure")
            ax.errorbar(g.exposure, g.exposed_minus_withheld, yerr=[g.exposed_minus_withheld - g.lo,
                                                                    g.hi - g.exposed_minus_withheld],
                        fmt="o-", color=color, capsize=3, label=f"context erased {rate:.0%}")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("exposure count")
        ax.set_ylabel("exposed − withheld (post − pre)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(out / "exposure_effect.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
