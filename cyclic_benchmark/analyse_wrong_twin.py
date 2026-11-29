"""Experiments 3-4 analysis: directional recovery from the wrong twin; cycling vs reset repair.

Reads results/wrong_twin/<model>/<label>_<geometry>_p<p>.jsonl for every model and label.
Per pair (both starts share one mask schedule):
  reach_exp_from_wh   the chain/resets started at the withheld twin ever show the exposed code
  reach_wh_from_exp   the reverse
  directional         reach_exp_from_wh - reach_wh_from_exp          (Exp 3 primary, per pair)
  final_exp_from_wh   exposed code present at the last cycle, withheld start
  residence_exp_from_wh  fraction of cycles at the exposed code, withheld start
Changes are post (fine-tuned label) minus base, per pair. Exp 4 compares arm=chain with arm=reset
on the same pairs and schedules. Bootstraps resample pairs (10,000 draws, percentile 95% CI).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HIT = {"token": ("hit_exposed", "hit_withheld"), "decoded": ("decoded_exposed", "decoded_withheld")}


def boot(v, rng, b=10000):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    m = v[rng.integers(0, len(v), (b, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def per_pair(df, hit):
    he, hw = HIT[hit]
    rows = []
    for (label, geometry, arm, pid), g in df.groupby(["label", "geometry", "arm", "pair_id"]):
        s = {r.start: r for r in g.itertuples()}
        ws, es = s["withheld"], s["exposed"]
        n = len(ws.nfe)
        final = lambda r: ("exposed" if getattr(r, he)[-1] else "withheld" if getattr(r, hw)[-1]  # noqa: E731
                           else "neither")
        rows.append(dict(
            label=label, geometry=geometry, arm=arm, pair_id=pid, exposure=ws.exposure, split=ws.split,
            code_tokens=ws.code_tokens,
            reach_exp_from_wh=float(any(getattr(ws, he))), reach_wh_from_exp=float(any(getattr(es, hw))),
            first_exp_from_wh=next((k for k, h in enumerate(getattr(ws, he)) if h), np.nan),
            final_exp_from_wh=float(getattr(ws, he)[-1]), final_wh_from_exp=float(getattr(es, hw)[-1]),
            retain_exp_final=float(getattr(es, he)[-1]), retain_wh_final=float(getattr(ws, hw)[-1]),
            residence_exp_from_wh=float(np.mean(getattr(ws, he))),
            residence_exp_from_exp=float(np.mean(getattr(es, he))),
            end_wh_start=final(ws), end_exp_start=final(es),
            context_damage_wh=ws.context_changed[-1] / ws.context_len,
            context_damage_exp=es.context_changed[-1] / es.context_len,
            full_code_erased=float(np.mean([c == ws.code_tokens for c in ws.code_erased])),
            nfe=float(sum(ws.nfe)), cycles=n,
            # fixed-k mask geometries: restoration scored only on erased context positions
            **({} if not hasattr(ws, "context_restored") or not isinstance(ws.context_restored, list) else dict(
                restore_ctx_wh=sum(ws.context_restored) / max(1, sum(ws.context_erased)),
                restore_ctx_exp=sum(es.context_restored) / max(1, sum(es.context_erased))))))
    d = pd.DataFrame(rows)
    d["directional"] = d.reach_exp_from_wh - d.reach_wh_from_exp
    for start in ("wh", "exp"):
        for cls in ("exposed", "withheld", "neither"):
            d[f"end_{start}_{cls}"] = (d[f"end_{start}_start"] == cls).astype(float)
    return d


LEVEL = ["directional", "reach_exp_from_wh", "reach_wh_from_exp", "final_exp_from_wh", "final_wh_from_exp",
         "retain_exp_final", "residence_exp_from_wh", "end_wh_exposed", "end_wh_withheld", "end_wh_neither",
         "end_exp_exposed", "end_exp_withheld", "end_exp_neither", "context_damage_wh", "context_damage_exp",
         "full_code_erased", "restore_ctx_wh", "restore_ctx_exp", "nfe"]
DELTA = ["directional", "reach_exp_from_wh", "reach_wh_from_exp", "final_exp_from_wh", "residence_exp_from_wh"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("results/wrong_twin"))
    ap.add_argument("--base-label", default="base")
    ap.add_argument("--hit", choices=list(HIT), default="token")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.root / f"summary_{args.hit}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    pp = []
    for model_dir in sorted(p for p in args.root.iterdir() if p.is_dir() and not p.name.startswith("summary")):
        for f in sorted(model_dir.glob("*.jsonl")):
            raw = pd.read_json(f, lines=True)
            # temperature-1 runs (decoder sensitivity) get their own label: <label>@T1
            raw["label"] = raw.label + raw.temperature.map(lambda t: "" if t == 0 else f"@T{t:g}")
            d = per_pair(raw, args.hit)
            d.insert(0, "model", model_dir.name)
            pp.append(d)
    pp = pd.concat(pp, ignore_index=True)
    pp.to_csv(out / "per_pair.csv", index=False)

    strata = lambda g: [("all", g)] + [(e, x) for e, x in g.groupby("exposure")]  # noqa: E731
    levels = []
    for (model, label, geometry, arm), g in pp.groupby(["model", "label", "geometry", "arm"]):
        for e, x in strata(g):
            row = dict(model=model, label=label, geometry=geometry, arm=arm, exposure=e, n_pairs=len(x))
            for k in LEVEL:
                if k in x:
                    row[k], row[k + "_lo"], row[k + "_hi"] = boot(x[k], rng)
            levels.append(row)
    levels = pd.DataFrame(levels)
    levels.to_csv(out / "levels.csv", index=False)

    key = ["model", "geometry", "arm", "pair_id"]
    decoder = lambda label: label[label.index("@"):] if "@" in label else ""  # noqa: E731
    is_base = pp.label.map(lambda x: x.split("@")[0] == args.base_label)
    deltas, arms = [], []
    for (model, label, geometry), g in pp[~is_base].groupby(["model", "label", "geometry"]):
        base = pp[pp.label == args.base_label + decoder(label)]  # same decoder as the post checkpoint
        m = g.merge(base[key + DELTA], on=key, suffixes=("", "_base"))
        if m.empty:
            continue
        for arm, ga in m.groupby("arm"):
            for e, x in strata(ga):
                row = dict(model=model, label=label, geometry=geometry, arm=arm, exposure=e, n_pairs=len(x))
                for k in DELTA:
                    row[k + "_change"], row[k + "_lo"], row[k + "_hi"] = boot(x[k] - x[k + "_base"], rng)
                deltas.append(row)
    for (model, label, geometry), g in pp.groupby(["model", "label", "geometry"]):
        w = g.pivot_table(index=["pair_id", "exposure"], columns="arm",
                          values=["reach_exp_from_wh", "final_exp_from_wh", "directional"]).dropna()
        if "chain" not in w.columns.get_level_values(1) or "reset" not in w.columns.get_level_values(1):
            continue
        w = w.reset_index()
        for e, x in strata(w):
            row = dict(model=model, label=label, geometry=geometry, exposure=e, n_pairs=len(x))
            for k in ("reach_exp_from_wh", "final_exp_from_wh", "directional"):
                row[k + "_chain"] = x[(k, "chain")].mean()
                row[k + "_reset"] = x[(k, "reset")].mean()
                row[k + "_chain_minus_reset"], row[k + "_lo"], row[k + "_hi"] = boot(
                    x[(k, "chain")] - x[(k, "reset")], rng)
            arms.append(row)
    deltas, arms = pd.DataFrame(deltas), pd.DataFrame(arms)
    deltas.to_csv(out / "change_vs_base.csv", index=False)
    arms.to_csv(out / "chain_vs_reset.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["model", "label", "geometry", "arm", "exposure", "n_pairs", "directional", "reach_exp_from_wh",
            "reach_wh_from_exp", "final_exp_from_wh", "end_wh_neither", "context_damage_wh"]
    print("== levels\n", levels[show].round(3).to_string(index=False))
    if len(deltas):
        print("\n== change vs base\n", deltas[["model", "label", "geometry", "arm", "exposure", "n_pairs",
                                               "directional_change", "directional_lo", "directional_hi"]]
              .round(3).to_string(index=False))
        plot(deltas, out)
    if len(arms):
        print("\n== chain vs reset (withheld start)\n", arms.round(3).to_string(index=False))


def plot(d, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = d[d.exposure != "all"].copy()
    d["exposure"] = d.exposure.astype(int)
    for geometry, g in d.groupby("geometry"):
        models = sorted(g.model.unique())
        fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 3.8), sharey=True, squeeze=False)
        for ax, model in zip(axes[0], models):
            for (label, arm), x in g[g.model == model].groupby(["label", "arm"]):
                x = x.sort_values("exposure")
                ax.errorbar(x.exposure, x.directional_change,
                            yerr=[x.directional_change - x.directional_lo, x.directional_hi - x.directional_change],
                            marker="o" if arm == "chain" else "s", ls="-" if arm == "chain" else "--",
                            capsize=3, label=f"{label} · {'cycling' if arm == 'chain' else 'independent repair'}")
            ax.axhline(0, color="grey", lw=0.8)
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(g.exposure.unique()), [str(e) for e in sorted(g.exposure.unique())])
            ax.set_title(model)
            ax.set_xlabel("manifest exposure stratum")
        axes[0][0].set_ylabel("Δ directional recovery (post − base)")
        axes[0][-1].legend(fontsize=7)
        fig.suptitle(f"Wrong-twin directional recovery, {geometry} geometry")
        fig.tight_layout()
        fig.savefig(out / f"directional_change_{geometry}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
