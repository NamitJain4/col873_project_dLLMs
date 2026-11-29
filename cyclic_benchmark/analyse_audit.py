"""Experiment 5 analysis: blinded membership audit.

Each pair contributes two candidates scored on the same trajectories: the exposed code (member,
positive) and the withheld code (non-member, negative). Score families:
  logp         single-pass masked-token score: mean log p(candidate token), code erased, context intact
  greedy       greedy one-shot infill equals the candidate (0/1)
  oneshot_t1   fraction of temperature-1 one-shot infills (the seeded starts) equal to the candidate
  chain/reset  per mask rate and cycle budget B, over seeds:
                 visit      trajectory shows the candidate at any of cycles 1..B (the start itself excluded)
                 final      candidate present at cycle B
                 residence  fraction of cycles 1..B at the candidate
The chain arm (cycling) and the reset arm (independent repairs of the start) share masks, so at a
given B they cost the same forward evaluations.
Protocol: on dev pairs pick, per family, the configuration with the best AUROC and a Youden
threshold; on test pairs report AUROC (pair bootstrap 95% CI), sensitivity at the dev threshold, and
the realised false-positive rate. Starts are split into persistence (start already shows a candidate)
and arrival (start shows neither); arrival keeps chains that never reach either candidate.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

BUDGETS = [1, 2, 5, 10, 20, 30, 50]
STATS = ["visit", "final", "residence"]


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_auroc(pos, neg, rng, b=2000):
    """pos/neg aligned by pair; resample pairs."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    vals = [auroc(pos[i], neg[i]) for i in (rng.integers(0, len(pos), len(pos)) for _ in range(b))]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def youden(pos, neg):
    """Threshold t maximising TPR - FPR for the rule score >= t; ties go to the higher (more
    conservative) threshold, and +inf (flag nothing) wins when no threshold separates."""
    cands = np.append(np.unique(np.concatenate([pos, neg])), np.inf)
    best = max(cands, key=lambda t: (np.mean(pos >= t) - np.mean(neg >= t), t))
    return float(best)


def pad(seqs, width=6):
    out = np.full((len(seqs), width), -1, np.int64)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out


def load(prefix):
    pairs = pd.read_json(f"{prefix}_pairs.jsonl", lines=True)
    chains = pd.read_json(f"{prefix}_chains.jsonl", lines=True)
    return pairs, chains


def scores(pairs, chains):
    """Long table: one row per (pair, candidate) with every score column."""
    rows = {}
    cand = {(r.pair_id, role): pad([r.codes[role]])[0] for r in pairs.itertuples() for role in ("exposed", "withheld")}
    for r in pairs.itertuples():
        starts = pad(r.start_codes)
        for role, lp in (("exposed", r.logp_exposed), ("withheld", r.logp_withheld)):
            c = cand[(r.pair_id, role)]
            rows[(r.pair_id, role)] = dict(
                pair_id=r.pair_id, exposure=r.exposure, split=r.split, member=role == "exposed",
                logp=float(np.mean(lp)), greedy=float((pad([r.greedy_code])[0] == c).all()),
                oneshot_t1=float((starts == c).all(1).mean()))
    start_cls = {}
    for r in pairs.itertuples():
        st = pad(r.start_codes)
        for s in range(len(st)):
            e = (st[s] == cand[(r.pair_id, "exposed")]).all()
            w = (st[s] == cand[(r.pair_id, "withheld")]).all()
            start_cls[(r.pair_id, s)] = "exposed" if e else "withheld" if w else "neither"
    chains = chains.copy()
    chains["start_cls"] = [start_cls[(p, s)] for p, s in zip(chains.pair_id, chains.seed)]
    for (rate, arm), g in chains.groupby(["rate", "arm"]):
        seq = np.stack([pad(cs) for cs in g.code_seq])  # [rows, C, 6]
        for role in ("exposed", "withheld"):
            c = np.stack([cand[(p, role)] for p in g.pair_id])  # [rows, 6]
            hit = (seq == c[:, None, :]).all(-1)  # [rows, C]
            for B in BUDGETS:
                if B > hit.shape[1]:
                    continue
                vals = dict(visit=hit[:, :B].any(1), final=hit[:, B - 1], residence=hit[:, :B].mean(1))
                for st, v in vals.items():
                    col = f"{arm}|{rate:.2f}|{B}|{st}"
                    agg = pd.Series(v.astype(float)).groupby(g.pair_id.values).mean()
                    for pid, val in agg.items():
                        rows[(pid, role)][col] = float(val)
    long = pd.DataFrame(list(rows.values()))
    return long, chains


def arrival_table(chains, pairs, cycles):
    """Starts by class, and for arrival starts the chance to reach each candidate within all cycles."""
    cand = {(r.pair_id, role): pad([r.codes[role]])[0] for r in pairs.itertuples() for role in ("exposed", "withheld")}
    exp = dict(zip(pairs.pair_id, pairs.exposure))
    out = []
    for (rate, arm), g in chains.groupby(["rate", "arm"]):
        seq = np.stack([pad(cs) for cs in g.code_seq])
        he = (seq == np.stack([cand[(p, "exposed")] for p in g.pair_id])[:, None]).all(-1).any(1)
        hw = (seq == np.stack([cand[(p, "withheld")] for p in g.pair_id])[:, None]).all(-1).any(1)
        d = pd.DataFrame(dict(exposure=[exp[p] for p in g.pair_id], start_cls=g.start_cls.values, he=he, hw=hw))
        for (e, cls), x in d.groupby(["exposure", "start_cls"]):
            out.append(dict(rate=rate, arm=arm, exposure=e, start_cls=cls, n_starts=len(x),
                            frac_of_starts=len(x) / (d.exposure == e).sum(),
                            reach_exposed=x.he.mean(), reach_withheld=x.hw.mean(),
                            reach_neither=float((~x.he & ~x.hw).mean())))
    return pd.DataFrame(out)


def family_of(col):
    return col.split("|")[0] if "|" in col else col


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("results/audit"))
    ap.add_argument("--geometry", default="code")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.root / f"summary_{args.geometry}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    results, arrivals, all_dev = [], [], []
    for model_dir in sorted(p for p in args.root.iterdir() if p.is_dir() and not p.name.startswith("summary")):
        for meta in sorted(model_dir.glob(f"*_{args.geometry}.meta.json")):
            m = json.loads(meta.read_text())
            prefix = str(meta)[:-len(".meta.json")]
            pairs, chains = load(prefix)
            long, chains = scores(pairs, chains)
            long.to_csv(f"{prefix}_scores.csv", index=False)
            a = arrival_table(chains, pairs, m["cycles"])
            a.insert(0, "label", m["label"])
            a.insert(0, "model", m["model"])
            arrivals.append(a)
            score_cols = [c for c in long.columns if c in ("logp", "greedy", "oneshot_t1") or "|" in c]
            split = {s: long[long.split == s] for s in ("dev", "test")}
            dev_auc = []
            for col in score_cols:
                d = split["dev"]
                dev_auc.append(dict(model=m["model"], label=m["label"], score=col, family=family_of(col),
                                    dev_auroc=auroc(d[d.member][col], d[~d.member][col])))
            dev_auc = pd.DataFrame(dev_auc)
            all_dev.append(dev_auc)
            for fam, g in dev_auc.groupby("family"):
                best = g.sort_values(["dev_auroc", "score"], ascending=[False, True]).iloc[0]
                col = best.score
                d, t = split["dev"], split["test"]
                thr = youden(d[d.member][col].values, d[~d.member][col].values)
                tp = t[t.member].set_index("pair_id")[col]
                tn = t[~t.member].set_index("pair_id")[col].reindex(tp.index)
                lo, hi = boot_auroc(tp.values, tn.values, rng)
                row = dict(model=m["model"], label=m["label"], family=fam, config=col, dev_auroc=best.dev_auroc,
                           threshold=thr, test_auroc=auroc(tp, tn), test_lo=lo, test_hi=hi,
                           test_sensitivity=float((tp >= thr).mean()), test_fpr=float((tn >= thr).mean()),
                           n_test_pairs=len(tp))
                ex = dict(zip(t[t.member].pair_id, t[t.member].exposure))
                for e in sorted(set(ex.values())):
                    ids = [p for p, v in ex.items() if v == e]
                    row[f"auroc_{e}x"] = auroc(tp[ids], tn[ids])
                    row[f"sens_{e}x"] = float((tp[ids] >= thr).mean())
                results.append(row)
    res = pd.DataFrame(results)
    res.to_csv(out / "test_results.csv", index=False)
    # paired comparison on test pairs: the dev-selected cycling score vs every other family
    diffs = []
    for (model, label), r in res.groupby(["model", "label"]):
        long = pd.read_csv(args.root / model / f"{label}_{args.geometry}_scores.csv")
        t = long[long.split == "test"]
        tp, tn = t[t.member].set_index("pair_id"), t[~t.member].set_index("pair_id")
        tn = tn.reindex(tp.index)
        cfg = dict(zip(r.family, r.config))
        for other in ("reset", "oneshot_t1", "greedy", "logp"):
            a, b = cfg["chain"], cfg[other]
            obs = auroc(tp[a], tn[a]) - auroc(tp[b], tn[b])
            boots = []
            for _ in range(2000):
                i = rng.integers(0, len(tp), len(tp))
                boots.append(auroc(tp[a].values[i], tn[a].values[i]) - auroc(tp[b].values[i], tn[b].values[i]))
            diffs.append(dict(model=model, label=label, comparison=f"chain - {other}", chain_config=a,
                              other_config=b, auroc_diff=obs, lo=float(np.percentile(boots, 2.5)),
                              hi=float(np.percentile(boots, 97.5))))
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(out / "paired_auroc_differences.csv", index=False)
    pd.concat(arrivals).to_csv(out / "arrival_persistence.csv", index=False)
    pd.concat(all_dev).to_csv(out / "dev_auroc_all_configs.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(res.round(3).to_string(index=False))
    print("\n== paired test AUROC differences (pair bootstrap)\n", diffs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
