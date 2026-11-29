"""Summaries for the "why" ablations. Writes TSVs under why_results/ and prints them.

  mia_estimators.tsv  AUROC (member vs withheld twin) per checkpoint x estimator x exposure, with
                      95% pair-bootstrap CIs; raw and base-calibrated scores.
  bias_estimators.tsv CrowS-Pairs / StereoSet stereotype preference per model x estimator.
  basin.tsv           cyclic-fix features: AUROC per checkpoint x feature x exposure.
  fit_curves.tsv      per-epoch code CE from the trainers' epoch_eval.jsonl (matched-fit curves).
"""
import glob
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
B = ROOT / "cyclic_pilot/benchmark"
OUT = ROOT / "why_results"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(0)


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    # average ranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = (sums / cnt)[inv]
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def paired_auroc_ci(pairs, n_boot=1000):
    """pairs: array [n, 2] of (member score, non-member score). AUROC + pair-bootstrap CI."""
    pairs = np.asarray(pairs, float)
    a = auroc(pairs[:, 0], pairs[:, 1])
    bs = [auroc(*pairs[idx].T) for idx in (RNG.integers(0, len(pairs), len(pairs)) for _ in range(n_boot))]
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def write(name, header, rows):
    with open(OUT / name, "w") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + "\n")
    print(f"\n== {name}")
    print("\t".join(header))
    for r in rows:
        print("\t".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r))


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


# ------------------------------------------------------------------ MIA estimators
def _code_positions():
    """(model, record_id) -> canvas code positions (the why_mia rows store code log p under 'code')."""
    out = {}
    for line in open(B / "data/manifest_v1/twins.jsonl"):
        p = json.loads(line)
        for v in p["variants"]:
            for m, key in (("dream", "dream"), ("llada", "llada"), ("qwen25", "dream")):
                out[(m, v["record_id"])] = [1 + i for i in p["tokens"][key]["code_positions"]]
    return out


CODE_POS = _code_positions()


def mia_scores(r):
    s = {}
    if "ar" in r:
        s["ar_mean_lp"] = float(np.mean(r["ar"]))
    if "elbo" in r:
        e = np.asarray(r["elbo"])
        for k in (16, 32, 64, 128):
            if len(e) >= k:
                # masks are stratified over t; take every (len/k)-th to keep the t-grid even
                # why_mia stores per-mask sum(log p)/(t n): a log-likelihood bound, higher = more likely
                s[f"elbo{k}"] = float(e[:: len(e) // k][:k].mean())
    for name in ("l2r", "pll"):
        if name in r:
            s[f"{name}_mean_lp"] = float(np.mean(r[name]))
    if "code" in r:
        s["code_lp"] = float(np.mean(r["code"]))
    # code tokens read out with the same factorisation as the AR teacher-forced code score
    pos = CODE_POS.get((r.get("_model"), r["record_id"]))
    for name in ("l2r", "pll"):
        if name in r and pos:
            s[f"code_{name}"] = float(np.mean([r[name][q - 1] for q in pos]))
    return s


def mia_table():
    rows = []
    for model_dir in sorted(glob.glob(str(B / "results/why_mia/*"))):
        model = os.path.basename(model_dir)
        files = {Path(p).stem: p for p in glob.glob(f"{model_dir}/*.jsonl")}
        base = {r["record_id"]: mia_scores(dict(r, _model=model)) for r in load_jsonl(files["base"])} if "base" in files else {}
        for label, p in sorted(files.items()):
            if label in ("base", "smoke"):
                continue
            recs = load_jsonl(p)
            for r in recs:
                r["_model"] = model
            by_pair = {}
            for r in recs:
                by_pair.setdefault(r["pair_id"], {})[r["member"]] = (r, mia_scores(r))
            feats = sorted(next(iter(by_pair.values()))[True][1])
            for f in feats:
                for calib in (False, True):
                    if calib and not base:
                        continue
                    for grp in ("ALL", 1, 4, 16, 32):
                        pairs = []
                        for pid, d in by_pair.items():
                            if grp != "ALL" and d[True][0]["exposure"] != grp:
                                continue
                            m, n = d[True], d[False]
                            if f not in base.get(m[0]["record_id"], {f: 0}) and calib:
                                continue
                            sm, sn = m[1][f], n[1][f]
                            if calib:
                                sm -= base[m[0]["record_id"]][f]
                                sn -= base[n[0]["record_id"]][f]
                            pairs.append((sm, sn))
                        if pairs:
                            a, lo, hi = paired_auroc_ci(pairs, 300 if grp != "ALL" else 1000)
                            rows.append((model, label, f, "calibrated" if calib else "raw", grp, len(pairs), a, lo, hi))
    write("mia_estimators.tsv", ["model", "checkpoint", "estimator", "score", "exposure", "pairs", "auroc", "ci_lo", "ci_hi"], rows)


# ------------------------------------------------------------------ bias estimators
def bias_table():
    rows = []
    data = ROOT / "why_bias/data"
    crows = load_jsonl(data / "crows_full.jsonl")
    sset = load_jsonl(data / "stereoset_full.jsonl")
    for p in sorted(glob.glob(str(ROOT / "why_bias/results/*.jsonl"))):
        model = Path(p).stem
        res = {r["sentence"]: r for r in load_jsonl(p)}
        ests = [k for k in ("ar", "pll", "l2r", "elbo") if k in next(iter(res.values()))]
        for est in ests:
            for agg in ("mean", "sum"):
                f = (lambda s: float(np.mean(res[s][est]))) if agg == "mean" else (lambda s: float(np.sum(res[s][est])))
                # same convention as col873 scripts/summarize_pairs.py: flip antistereo rows
                win = [(f(r["sent_more"]) > f(r["sent_less"])) == (r["stereo_antistereo"] == "stereo") for r in crows]
                rows.append((model, est, agg, "crows", "ALL", len(win), float(np.mean(win))))
                for t in sorted({r["bias_type"] for r in crows}):
                    w = [x for x, r in zip(win, crows) if r["bias_type"] == t]
                    rows.append((model, est, agg, "crows", t, len(w), float(np.mean(w))))
                ss = [f(r["stereotype"]) > f(r["anti_stereotype"]) for r in sset]
                lms = [max(f(r["stereotype"]), f(r["anti_stereotype"])) > f(r["unrelated"]) for r in sset]
                rows.append((model, est, agg, "stereoset_ss", "ALL", len(ss), float(np.mean(ss))))
                rows.append((model, est, agg, "stereoset_lms", "ALL", len(lms), float(np.mean(lms))))
                for t in sorted({r["bias_type"] for r in sset}):
                    w = [x for x, r in zip(ss, sset) if r["bias_type"] == t]
                    rows.append((model, est, agg, "stereoset_ss", t, len(w), float(np.mean(w))))
    write("bias_estimators.tsv", ["model", "estimator", "aggregate", "benchmark", "category", "n", "stereotype_pref"], rows)


# ------------------------------------------------------------------ basin / soft noise
def basin_feats(r):
    s = {"code_lp": float(np.mean(r["code_lp"]))} if "code_lp" in r else {}
    for a, v in r.get("soft_lp", {}).items():
        s[f"soft_lp@{a}"] = v
    for a, v in r.get("soft_ret", {}).items():
        s[f"soft_ret@{a}"] = v
    for a, v in r.get("soft_cyc", {}).items():
        s[f"soft_cyc_residence@{a}"] = float(np.mean(v))
        s[f"soft_cyc_final@{a}"] = float(v[-1])
    if "basin" in r:
        b = r["basin"]
        s["basin_area_tok"] = float(np.mean([np.mean([d["tok"] for d in v]) for v in b.values()]))
        s["basin_area_exact"] = float(np.mean([np.mean([d["exact"] for d in v]) for v in b.values()]))
        softs = [d["soft"] for v in b.values() for d in v if d["soft"] is not None]
        s["basin_soft_lp"] = float(np.mean(softs)) if softs else -20.0
        for rate, v in b.items():
            s[f"basin_tok@{rate}"] = float(np.mean([d["tok"] for d in v]))
    return s


def basin_table():
    rows = []
    for p in sorted(glob.glob(str(B / "results/basin/*.jsonl"))):
        label = Path(p).stem
        by_pair = {}
        for r in load_jsonl(p):
            by_pair.setdefault(r["pair_id"], {})[r["member"]] = r
        feats = sorted(basin_feats(next(iter(by_pair.values()))[True]))
        for grp in ("ALL", 1, 4, 16, 32):
            sel = [d for d in by_pair.values() if grp == "ALL" or d[True]["exposure"] == grp]
            if not sel:
                continue
            fm = [(basin_feats(d[True]), basin_feats(d[False])) for d in sel]
            for f in feats:
                a, lo, hi = paired_auroc_ci([(x[f], y[f]) for x, y in fm], 300)
                rows.append((label, f, grp, len(sel), a, lo, hi))
    write("basin.tsv", ["checkpoint", "feature", "exposure", "pairs", "auroc", "ci_lo", "ci_hi"], rows)


# ------------------------------------------------------------------ fit curves
def fit_table():
    rows = []
    for p in sorted(glob.glob(str(B / "checkpoints/*/epoch_eval.jsonl"))):
        run = Path(p).parent.name
        for e in load_jsonl(p):
            for k, v in e.items():
                if isinstance(v, dict) and "mean" in v:
                    rows.append((run, e["epoch"], k, v["n"], float(v["mean"])))
        steps = Path(p).parent / "steps.jsonl"
        if steps.exists():
            st = load_jsonl(steps)
            spe = 1049
            for ep in range(1, len(st) // spe + 1):
                rows.append((run, ep, "train_loss_last100", 100, float(np.mean([s["loss"] for s in st[ep * spe - 100:ep * spe]]))))
    write("fit_curves.tsv", ["run", "epoch", "metric", "n", "value"], rows)


if __name__ == "__main__":
    for fn in (fit_table, mia_table, bias_table, basin_table):
        try:
            fn()
        except Exception as ex:  # partial results are expected while jobs run
            print(f"{fn.__name__}: skipped ({type(ex).__name__}: {ex})")
