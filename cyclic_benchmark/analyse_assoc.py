"""Follow-up 5 analysis: association vs template.

Per model, checkpoint, condition (original / paraphrase / combination) and exposure stratum:
  fill rates      greedy fill of the code slot equals A's exposed code, A's withheld twin code, or (in the
                  combination) the code of the record B that lent its person and place
  code gap        log p(A exposed) - log p(A withheld) per token, and log p(B exposed) - log p(A withheld)
  template / field  mean log p of template tokens and of field-value tokens
Changes vs the model's own base are paired by pair. Bootstraps resample pairs (10,000 draws).
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/assoc"
METRICS = ["fill_is_exposed", "fill_is_withheld", "fill_is_partner", "gap_exposed", "gap_partner",
           "lp_template", "lp_field"]


def boot(v, rng, b=10000):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return np.nan, np.nan, np.nan
    m = v[rng.integers(0, len(v), (b, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    rng = np.random.default_rng(0)
    frames = []
    for f in sorted(ROOT.glob("*/*.jsonl")):
        x = pd.read_json(f, lines=True)
        x.insert(0, "label", f.stem)
        x.insert(0, "model", f.parent.name)
        frames.append(x)
    d = pd.concat(frames, ignore_index=True)
    for c in ("fill_is_exposed", "fill_is_withheld", "fill_is_partner"):
        d[c] = d[c].astype(float)
    d["gap_exposed"] = d.code_lp_exposed - d.code_lp_withheld
    d["gap_partner"] = d.code_lp_partner - d.code_lp_withheld if "code_lp_partner" in d else np.nan
    out = ROOT / "summary"
    out.mkdir(exist_ok=True)
    rows = []
    for key, g in d.groupby(["model", "label", "condition", "exposure"]):
        row = dict(zip(["model", "label", "condition", "exposure"], key), n=len(g))
        for m in METRICS:
            row[m], row[m + "_lo"], row[m + "_hi"] = boot(g[m], rng)
        rows.append(row)
    lv = pd.DataFrame(rows)
    lv.to_csv(out / "levels.csv", index=False)
    rows = []
    for (model, label), g in d[d.label != "base"].groupby(["model", "label"]):
        b = d[(d.model == model) & (d.label == "base")]
        if b.empty:
            continue
        m = g.merge(b, on=["pair_id", "condition"], suffixes=("", "_base"))
        for (cond, e), x in m.groupby(["condition", "exposure"]):
            row = dict(model=model, label=label, condition=cond, exposure=e, n=len(x))
            for k in ("gap_exposed", "gap_partner", "lp_template", "lp_field"):
                row[k + "_change"], row[k + "_lo"], row[k + "_hi"] = boot(x[k] - x[k + "_base"], rng)
            rows.append(row)
    ch = pd.DataFrame(rows)
    ch.to_csv(out / "change_vs_base.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    show = ["model", "label", "condition", "exposure", "n", "fill_is_exposed", "fill_is_partner", "fill_is_withheld",
            "gap_exposed", "gap_partner", "lp_template", "lp_field"]
    print(lv[show].round(3).to_string(index=False))
    if len(ch):
        print("\n== change vs base\n", ch.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
