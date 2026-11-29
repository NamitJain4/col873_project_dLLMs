"""Follow-up: when does the exposure effect emerge?

For every saved checkpoint of every run, per twin record:
  presentations   realized training presentations of that record before the checkpoint (from the
                  presentation logs; a checkpoint step-S contains steps 0..S-1), and how many of them
                  masked the whole code
  logp            masked-code score: mean log p(true code token), code erased, context intact
                  (swap_control.py 'own' rows for exposed records, 'withheld' rows for withheld ones)
  greedy_exact    exact one-shot recovery, greedy repair, intact context (infill.py, rate 0)
  t1_exact        the same over 8 temperature-1 repairs (fraction)
  cyclic_visit    cyclic detection at a fixed operating point, frozen before looking at these
                  checkpoints: blind audit, code-only geometry, p = 0.5, greedy cycling, budget 50
                  cycles, fraction of 4 seeds whose chain visits this record's code; a record is
                  'detected' when at least one seed visits (threshold 0.25)
Runs: base (step 0), one-pass full fine-tune (lr 1e-5; 10/25/50/100% checkpoints),
4-epoch full (lr 2e-5) and 4-epoch LoRA (lr 1e-4) with epoch-end checkpoints.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = {  # run -> (checkpoint dir pattern, steps, infill/swap/audit label pattern)
    "full-1pass": ("{m}-full-main", [105, 262, 524, 1049], "full1p-step-{s:05d}"),
    "full-4ep": ("{m}-full-main-4ep", [1049, 2098, 3147, 4196], "full4ep-step-{s:05d}"),
    "lora-4ep": ("{m}-lora-main-4ep", [1049, 2098, 3147, 4196], "lora4ep-step-{s:05d}"),
}
LEGACY = {"full1p-step-01049": "full-step-01049"}  # round-1 final checkpoint used the older label


def presentations(ckdir, steps):
    """{step: (Counter presentations, Counter full-code-masked)} for twin records."""
    rows = []
    for f in sorted(ckdir.glob("presentations_rank*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r["kind"] == "twin":
                rows.append((r["step"], r["id"], r["code_masked"] == r["code_tokens"]))
    out = {}
    for s in steps:
        out[s] = (Counter(i for st, i, _ in rows if st < s), Counter(i for st, i, full in rows if st < s and full))
    return out


def first_existing(*paths):
    return next((p for p in paths if p.exists()), None)


def measures(model, label, design):
    """Per record_id dict of measures for one checkpoint label (missing files -> NaN)."""
    res = {}
    infl = HERE / "results/infill" / model
    legacy = LEGACY.get(label, label)
    sw = first_existing(infl / f"swap_{label}.jsonl", infl / f"swap_{legacy}.jsonl")
    if sw:
        d = pd.read_json(sw, lines=True)
        for r in d.itertuples():
            a = design["assignment"][r.pair_id]
            if r.kind == "own":
                res.setdefault(a["exposed_record"], {})["logp"] = r.mean_code_logprob
            elif r.kind == "withheld":
                res.setdefault(a["withheld_record"], {})["logp"] = r.mean_code_logprob
    r0 = first_existing(infl / f"r0_{label}.jsonl", infl / f"{legacy}.jsonl", infl / f"{label}.jsonl")
    if r0:
        d = pd.read_json(r0, lines=True)
        d = d[d.rate == 0]
        for r in d.itertuples():
            res.setdefault(r.record_id, {}).update(greedy_exact=float(r.greedy_exact), t1_exact=r.stochastic_exact)
    sc = HERE / "results/audit" / model / f"{label}_code_scores.csv"
    col = "chain|0.50|50|visit"
    if sc.exists():
        d = pd.read_csv(sc)
        if col in d.columns:
            for pid, member, v in zip(d.pair_id, d.member, d[col]):
                a = design["assignment"][pid]
                rid = a["exposed_record"] if member else a["withheld_record"]
                res.setdefault(rid, {}).update(cyclic_visit=float(v), cyclic_detected=float(v >= 0.25))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "results/emergence")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    design = json.loads((HERE / "data/manifest_v1/design_main.json").read_text())
    role = {}
    for pid, a in design["assignment"].items():
        role[a["exposed_record"]] = (pid, "exposed", a["exposure"])
        role[a["withheld_record"]] = (pid, "withheld", a["exposure"])
    rows = []
    for model in ("llada", "dream"):
        base = measures(model, "base", design)
        for rid, m in base.items():
            pid, rl, e = role[rid]
            rows.append(dict(model=model, run="base", step=0, epoch_frac=0.0, record_id=rid, pair_id=pid, role=rl,
                             stratum=e, presentations=0, full_code_masked=0, **m))
        for run, (pattern, steps, lab) in RUNS.items():
            ckdir = HERE / "checkpoints" / pattern.format(m=model)
            if not ckdir.exists():
                continue
            pres = presentations(ckdir, steps)
            for s in steps:
                meas = measures(model, lab.format(s=s), design)
                if not meas:
                    continue
                cnt, full = pres[s]
                for rid, m in meas.items():
                    pid, rl, e = role[rid]
                    rows.append(dict(model=model, run=run, step=s, epoch_frac=s / 1049, record_id=rid, pair_id=pid,
                                     role=rl, stratum=e, presentations=cnt.get(rid, 0),
                                     full_code_masked=full.get(rid, 0), **m))
    d = pd.DataFrame(rows)
    d.to_csv(args.out / "per_record.csv", index=False)
    meas_cols = ["logp", "greedy_exact", "t1_exact", "cyclic_visit", "cyclic_detected"]
    g = (d.groupby(["model", "run", "step", "role", "stratum"])
         .agg(n=("record_id", "size"), presentations=("presentations", "mean"),
              zero_presentation_records=("presentations", lambda x: int((x == 0).sum())),
              full_code_masked=("full_code_masked", "mean"), **{c: (c, "mean") for c in meas_cols})
         .reset_index())
    g.to_csv(args.out / "by_checkpoint.csv", index=False)
    by_count = (d[d.role == "exposed"].groupby(["model", "run", "step", "presentations"])
                .agg(n=("record_id", "size"), **{c: (c, "mean") for c in meas_cols}).reset_index())
    by_count.to_csv(args.out / "by_realized_count.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(g[g.role == "exposed"].round(3).to_string(index=False))
    print("\nwithheld records (0 presentations), max over checkpoints:")
    print(g[g.role == "withheld"].groupby(["model", "run"])[["greedy_exact", "t1_exact", "cyclic_detected"]]
          .max().round(3).to_string())
    plot(g, args.out)


def plot(g, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("logp", "masked-code log p (nats/token)"), ("greedy_exact", "exact one-shot recovery (greedy)"),
              ("cyclic_detected", "cyclic detection (p=0.5, 50 cycles)")]
    models = sorted(g.model.unique())
    colors = {"full-1pass": "tab:grey", "full-4ep": "tab:blue", "lora-4ep": "tab:green"}
    fig, axes = plt.subplots(len(panels), len(models), figsize=(6 * len(models), 3.4 * len(panels)), squeeze=False)
    for j, model in enumerate(models):
        for i, (col, title) in enumerate(panels):
            ax = axes[i][j]
            x = g[(g.model == model) & g[col].notna()]
            base = x[x.run == "base"]
            for (run, e), y in x[(x.role == "exposed") & (x.run != "base")].groupby(["run", "stratum"]):
                y = y.sort_values("step")
                ax.plot(y.presentations, y[col], marker="o", color=colors[run], alpha=0.35 + 0.15 * np.log2(e) / 5,
                        label=f"{run}, stratum {e}×" if True else None)
            wh = x[(x.role == "withheld") & (x.run != "base")]
            ax.scatter(np.zeros(len(wh)), wh[col], color="black", marker="x", s=14, label="withheld (0 presentations)")
            if len(base):
                ax.axhline(base[col].mean(), color="red", lw=0.8, ls=":", label="base")
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlabel("realized presentations of the record")
            ax.set_title(f"{model}: {title}", fontsize=9)
        handles, labels = axes[0][j].get_legend_handles_labels()
        uniq = dict(zip(labels, handles))
        axes[0][j].legend(uniq.values(), uniq.keys(), fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "emergence.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
