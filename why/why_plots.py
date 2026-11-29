"""Figures for the why-ablations, from why_results/*.tsv. Writes why_results/figures/*.png."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parent / "why_results"
F = R / "figures"
F.mkdir(exist_ok=True)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # fixed categorical order
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 150})


def rows(name):
    return list(csv.DictReader(open(R / name), delimiter="\t"))


def finish(ax, path, legend=True):
    if legend:
        ax.legend(frameon=False, fontsize=9)
    ax.figure.tight_layout()
    ax.figure.savefig(F / path)
    plt.close(ax.figure)
    print("wrote", F / path)


def mia_by_exposure():
    m = rows("mia_estimators.tsv")
    get = {(r["model"], r["checkpoint"], r["estimator"], r["score"], r["exposure"]): float(r["auroc"]) for r in m}
    exps = ["1", "4", "16", "32"]
    series = [("Qwen2.5 (AR)", "qwen25", "lora4ep-04196", "code_lp"),
              ("Dream, random masks", "dream", "lora4ep-04196", "code_l2r"),
              ("Dream, left-to-right masks", "dream", "lora4ep-suffix-04196", "code_l2r"),
              ("Dream, low mask ratio", "dream", "lora4ep-low-04196", "code_l2r"),
              ("Dream, high mask ratio", "dream", "lora4ep-high-04196", "code_l2r")]
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for i, (lab, mo, ck, est) in enumerate(series):
        ys = [get.get((mo, ck, est, "raw", e)) for e in exps]
        if None in ys:
            continue
        ax.plot(exps, ys, color=SERIES[i], marker=MARKERS[i], lw=2, ms=7, label=lab)
    ax.set_ylim(0.45, 1.02)
    ax.axhline(0.5, color=MUTED, lw=1, ls=":")
    ax.set_xlabel("presentations per epoch (exposure)")
    ax.set_ylabel("MIA AUROC (code tokens, left-to-right read-out)")
    ax.set_title("Memorisation after 4 epochs, same init and data", color=INK, fontsize=11, loc="left")
    finish(ax, "mia_by_exposure.png")


def bias_estimators():
    b = [r for r in rows("bias_estimators.tsv") if r["aggregate"] == "mean" and r["category"] == "ALL"]
    models = ["qwen_base", "qwen_instruct", "dream_base", "dream_instruct", "llada_base", "llada_instruct"]
    ests = [("ar", "teacher-forced (AR)"), ("pll", "one-token mask"), ("l2r", "left-to-right"), ("elbo", "random-mask ELBO")]
    for bench, title in (("crows", "CrowS-Pairs"), ("stereoset_ss", "StereoSet intrasentence")):
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        present = [m for m in models if any(r["model"] == m for r in b)]
        for i, (e, lab) in enumerate(ests):
            xs, ys = [], []
            for j, m in enumerate(present):
                v = [float(r["stereotype_pref"]) for r in b if r["model"] == m and r["estimator"] == e and r["benchmark"] == bench]
                if v:
                    xs.append(v[0]); ys.append(j)
            if xs:
                ax.scatter(xs, ys, color=SERIES[i], marker=MARKERS[i], s=55, label=lab, zorder=3,
                           edgecolors="white", linewidths=1.5)
        ax.set_yticks(range(len(present)), [m.replace("_", " ") for m in present])
        ax.axvline(0.5, color=MUTED, lw=1, ls=":")
        ax.set_xlabel("stereotype preference (0.5 = none)")
        ax.set_title(f"{title}: score depends on the estimator", color=INK, fontsize=11, loc="left")
        ax.invert_yaxis()
        finish(ax, f"bias_estimators_{bench}.png")


def cyclic_early():
    b = {(r["checkpoint"], r["feature"], r["exposure"]): float(r["auroc"]) for r in rows("basin.tsv")}
    cks = [("base", "dream-base"), ("10%", "dream-full1p-00105"), ("25%", "dream-full1p-00262"),
           ("50%", "dream-full1p-00524"), ("1 ep", "dream-full1p-01049"), ("2 ep", "dream-full4ep-02098"),
           ("4 ep", "dream-full4ep-04196")]
    feats = [("code_lp", "one-pass code log p (baseline)"), ("soft_lp@0.5", "embedding noise a=0.5"),
             ("soft_cyc_residence@0.5", "soft cycling residence"), ("basin_area_exact", "discrete basin (exact return)")]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    labels = [c[0] for c in cks]
    for i, (f, lab) in enumerate(feats):
        ys = [b.get((ck, f, "ALL")) for _, ck in cks]
        ax.plot(labels, ys, color=SERIES[i], marker=MARKERS[i], lw=2, ms=7, label=lab)
    ax.axhline(0.5, color=MUTED, lw=1, ls=":")
    ax.set_xlabel("Dream full fine-tune checkpoint (1st epoch fractions, then epochs)")
    ax.set_ylabel("MIA AUROC, all exposures")
    ax.set_title("Cyclic-denoising fixes vs one-pass log p", color=INK, fontsize=11, loc="left")
    finish(ax, "cyclic_early_checkpoints.png")


def fit_curves():
    f = rows("fit_curves.tsv")
    runs = [("qwen25-lora-main-4ep", "Qwen2.5 (AR)"), ("dream-lora-main-4ep", "Dream, random masks"),
            ("dream-lora-main-4ep-suffix", "Dream, left-to-right masks"), ("dream-lora-main-4ep-low", "Dream, low mask ratio"),
            ("dream-lora-main-4ep-high", "Dream, high mask ratio")]
    for exp in ("1", "32"):
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for i, (run, lab) in enumerate(runs):
            pts = sorted((int(r["epoch"]), float(r["value"]) - float(next(
                (q["value"] for q in f if q["run"] == run and q["epoch"] == r["epoch"]
                 and q["metric"] == f"code_ce/twin_withheld/{exp}"), "nan")))
                for r in f if r["run"] == run and r["metric"] == f"code_ce/twin_exposed/{exp}")
            if pts:
                ax.plot([p[0] for p in pts], [-p[1] for p in pts], color=SERIES[i], marker=MARKERS[i], lw=2, ms=7, label=lab)
        ax.set_xlabel("epoch")
        ax.set_ylabel("withheld minus exposed code CE (nats)")
        ax.set_title(f"Code-token memorisation gap, {exp}x exposure", color=INK, fontsize=11, loc="left")
        ax.set_xticks([1, 2, 3, 4])
        finish(ax, f"fit_gap_{exp}x.png")


if __name__ == "__main__":
    for fn in (mia_by_exposure, bias_estimators, cyclic_early, fit_curves):
        try:
            fn()
        except Exception as ex:
            print(fn.__name__, "skipped:", type(ex).__name__, ex)
