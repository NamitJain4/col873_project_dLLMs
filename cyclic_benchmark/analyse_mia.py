"""Membership-inference control: scores from mia.py features, dev/test protocol, paired uncertainty.

Scores (all oriented on dev pairs so that higher = member; the orientation is reported):
  gray-box   loss (mean token log p), elbo (diffusion: mean per-mask ELBO), zlib, mink20 (Min-K%),
             minkpp20 (Min-K%++), recall (ReCaLL ratio), ref_loss / ref_minkpp / ref_code (target minus
             its own pre-fine-tune base, record by record), sama (diffusion: sign-aggregated per-mask ELBO
             differences to the base, weighted 1/t), code_lp (targeted: mean log p of the code tokens)
  label-only greedy_<setting> (exact code), samples_exact_<setting>, samples_tokmatch_<setting>
             (setting: prefix = left context only; infill = full context, diffusion only)
  white-box  gradnorm_record, gradnorm_code, probe_code / probe_all (logistic-regression probes on
             per-layer hidden states; layer (every 4th + last) and regularisation chosen by pair-grouped
             5-fold CV on dev)
Test metrics: AUROC with a 2,000-draw pair bootstrap 95% CI, TPR at 1% and 5% FPR (from the test ROC),
pairwise accuracy (member scores above its own twin; ties count 1/2), and AUROC per exposure stratum.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
K = 0.2


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def tpr_at(pos, neg, fpr):
    """Largest TPR over thresholds whose FPR <= fpr (rule: score > threshold)."""
    neg = np.sort(np.asarray(neg, float))
    k = int(np.floor(fpr * len(neg)))  # negatives allowed above the threshold
    thr = neg[len(neg) - k - 1] if k < len(neg) else -np.inf
    return float(np.mean(np.asarray(pos, float) > thr))


def lowest(v, k=K):
    v = np.sort(np.asarray(v, float)[~np.isnan(v)])
    return float(v[:max(1, int(len(v) * k))].mean())


def load(path):
    return pd.read_json(path, lines=True)


def base_scores(f):
    s = pd.DataFrame(dict(record_id=f.record_id, pair_id=f.pair_id, member=f.member, exposure=f.exposure,
                          split=f.split))
    if "tok_lp" in f:
        lp = f.tok_lp.map(lambda v: np.asarray(v, float))
        s["loss"] = lp.map(np.nanmean)
        s["zlib"] = lp.map(np.nansum) / f.zlib_bytes
        s["mink20"] = lp.map(lowest)
        z = [(np.asarray(a, float) - np.asarray(m, float)) / np.asarray(d, float)
             for a, m, d in zip(f.tok_lp, f.tok_mu, f.tok_sd)]
        s["minkpp20"] = [lowest(v) for v in z]
        s["recall"] = f.recall_tok_lp.map(lambda v: np.nanmean(np.asarray(v, float))) / s.loss
        s["code_lp"] = f.code_lp.map(np.mean)
        if "mask_elbo" in f and f.mask_elbo.notna().all():
            s["elbo"] = -f.mask_elbo.map(np.mean)
    if "gen" in f:
        for setting in ("prefix", "infill"):
            if setting not in f.gen.iloc[0]:
                continue
            g = [x[setting] for x in f.gen]
            s[f"greedy_{setting}"] = [float(x["greedy"] == c) for x, c in zip(g, f.code_ids)]
            s[f"samples_exact_{setting}"] = [np.mean([sm == c for sm in x["samples"]]) for x, c in zip(g, f.code_ids)]
            s[f"samples_tokmatch_{setting}"] = [np.mean([np.mean(np.asarray(sm) == np.asarray(c)) for sm in x["samples"]])
                                                for x, c in zip(g, f.code_ids)]
    for c in ("gradnorm_record", "gradnorm_code"):
        if c in f:
            s[c] = f[c]
    return s


def add_reference(s, f, sb, fb):
    """Target minus its own base, matched by record."""
    b = sb.set_index("record_id")
    for c, src in (("ref_loss", "loss"), ("ref_minkpp", "minkpp20"), ("ref_code", "code_lp")):
        if src in s and src in b:
            s[c] = s[src].values - b.loc[s.record_id, src].values
    if "mask_elbo" in f and fb is not None and "mask_elbo" in fb:
        t = (np.arange(16) + 0.5) / 16
        w = 1 / t
        be = fb.set_index("record_id").loc[f.record_id, "mask_elbo"]
        s["sama"] = [float(np.sum(w * np.sign(np.asarray(eb) - np.asarray(et))) / w.sum())
                     for et, eb in zip(f.mask_elbo, be)]
    return s


def probes(hpath, s, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    h = np.load(hpath)
    rid = list(h["record_id"])
    order = [rid.index(r) for r in s.record_id]
    out = {}
    dev = (s.split == "dev").values
    y = s.member.values.astype(int)
    groups = s.pair_id.values
    for pool in ("code", "all"):
        X = h[pool][order].astype(np.float32)
        best = (-1, None, None)
        n_layers = X.shape[1]
        for layer in sorted(set(range(0, n_layers, 4)) | {n_layers - 1}):  # every 4th layer + last
            for C in (0.01, 0.1, 1.0):
                aucs = []
                for tr, va in GroupKFold(5).split(X[dev], y[dev], groups[dev]):
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
                    clf.fit(X[dev][tr, layer], y[dev][tr])
                    p = clf.decision_function(X[dev][va, layer])
                    aucs.append(auroc(p[y[dev][va] == 1], p[y[dev][va] == 0]))
                if np.mean(aucs) > best[0]:
                    best = (float(np.mean(aucs)), layer, C)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=best[2], max_iter=3000))
        clf.fit(X[dev][:, best[1]], y[dev])
        out[f"probe_{pool}"] = (clf.decision_function(X[:, best[1]]), dict(layer=best[1], C=best[2], cv_auroc=best[0]))
    return out


def evaluate(s, rng, family):
    rows, strata = [], []
    cols = [c for c in s.columns if c not in ("record_id", "pair_id", "member", "exposure", "split")]
    for c in cols:
        d = s[s.split == "dev"]
        t = s[s.split == "test"]
        dev_auc = auroc(d[d.member][c], d[~d.member][c])
        sign = 1.0 if dev_auc >= 0.5 else -1.0
        tp = t[t.member].set_index("pair_id")
        tn = t[~t.member].set_index("pair_id").reindex(tp.index)
        pos, neg = sign * tp[c].values, sign * tn[c].values
        boots = []
        for _ in range(2000):
            i = rng.integers(0, len(pos), len(pos))
            boots.append(auroc(pos[i], neg[i]))
        rows.append(dict(score=c, family=family.get(c, "gray-box"), orientation="+" if sign > 0 else "-",
                         dev_auroc=max(dev_auc, 1 - dev_auc), test_auroc=auroc(pos, neg),
                         lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)),
                         tpr_at_1fpr=tpr_at(pos, neg, 0.01), tpr_at_5fpr=tpr_at(pos, neg, 0.05),
                         pairwise_acc=float(np.mean((pos > neg) + 0.5 * (pos == neg))), n_test_pairs=len(pos)))
        for e in sorted(tp.exposure.unique()):
            m = (tp.exposure == e).values
            strata.append(dict(score=c, exposure=int(e), test_auroc=auroc(pos[m], neg[m])))
    return pd.DataFrame(rows), pd.DataFrame(strata)


FAMILY = {"greedy_prefix": "label-only", "greedy_infill": "label-only", "samples_exact_prefix": "label-only",
          "samples_exact_infill": "label-only", "samples_tokmatch_prefix": "label-only",
          "samples_tokmatch_infill": "label-only", "gradnorm_record": "white-box", "gradnorm_code": "white-box",
          "probe_code": "white-box", "probe_all": "white-box", "code_lp": "gray-box (targeted)",
          "ref_code": "gray-box (targeted, ref)", "ref_loss": "gray-box (ref)", "ref_minkpp": "gray-box (ref)",
          "sama": "gray-box (ref)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=HERE / "results/mia")
    ap.add_argument("--no-probes", action="store_true")
    args = ap.parse_args()
    out = args.root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    res, strat, probe_info = [], [], []
    for mdir in sorted(p for p in args.root.iterdir() if p.is_dir() and p.name != "summary"):
        base_f = mdir / "base_features.jsonl"
        fb = load(base_f) if base_f.exists() else None
        sb = base_scores(fb) if fb is not None else None
        for meta in sorted(mdir.glob("*.meta.json")):
            m = json.loads(meta.read_text())
            label = m["label"]
            f = load(mdir / f"{label}_features.jsonl")
            s = base_scores(f)
            if sb is not None and label != "base":
                s = add_reference(s, f, sb, fb)
            hp = mdir / f"{label}_hidden.npz"
            if hp.exists() and not args.no_probes:
                for k, (v, info) in probes(hp, s).items():
                    s[k] = v
                    probe_info.append(dict(model=m["model"], label=label, probe=k, **info))
            s.to_csv(mdir / f"{label}_scores.csv", index=False)
            r, st = evaluate(s, rng, FAMILY)
            for df in (r, st):
                df.insert(0, "label", label)
                df.insert(0, "model_family", m["family"])
                df.insert(0, "model", m["model"])
            res.append(r)
            strat.append(st)
    res, strat = pd.concat(res), pd.concat(strat)
    res.to_csv(out / "test_results.csv", index=False)
    strat.to_csv(out / "test_auroc_by_stratum.csv", index=False)
    if probe_info:
        pd.DataFrame(probe_info).to_csv(out / "probe_selection.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(res.round(3).to_string(index=False))
    wide = strat.pivot_table(index=["model", "label", "score"], columns="exposure", values="test_auroc")
    print(wide.round(3).to_string())


if __name__ == "__main__":
    main()
