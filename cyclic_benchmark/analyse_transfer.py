"""Follow-up 3 analysis: stability of one model's endpoints under another model.

Template items (base challengers): exact-return probability of starts and endpoints under the source
model and under the other model, the endpoint - start gain (paired by start), retokenized length ratio.
Code items: under each challenger (base / full / LoRA of each family), the fraction of challenge repairs
that keep the exposed code, the exact-return probability, split by source and whether the endpoint
carries the exposed code; original exposed / withheld records are the controls.
Bootstraps resample items (starts or pairs), 10,000 draws.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/transfer"


def boot(v, rng, b=10000):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return np.nan, np.nan, np.nan
    m = v[rng.integers(0, len(v), (b, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    rng = np.random.default_rng(0)
    d = pd.concat([pd.read_json(f, lines=True) for f in sorted(ROOT.glob("*/*.jsonl"))], ignore_index=True)
    d["log_len_ratio"] = np.log(d.n_tokens / d.source_tokens)
    d["relation"] = np.where(d.source == "manifest", "control",
                             np.where(d.source == d.challenger, "own", "cross"))
    out = ROOT / "summary"
    out.mkdir(exist_ok=True)
    # template endpoints
    t = d[d.kind.str.startswith("template")].copy()
    t["start_key"] = t.item_id.str.rsplit("/", n=1).str[0]
    rows = []
    for (src, ch, cohort), g in t.groupby(["source", "challenger", "cohort"]):
        w = g.pivot_table(index="start_key", columns="kind", values=["return_prob", "restored"])
        row = dict(source=src, challenger=ch, cohort=cohort, n=len(w))
        for k in ("template-start", "template-endpoint"):
            row[f"{k}_return"], row[f"{k}_lo"], row[f"{k}_hi"] = boot(w[("return_prob", k)], rng)
        row["gain"], row["gain_lo"], row["gain_hi"] = boot(w[("return_prob", "template-endpoint")]
                                                           - w[("return_prob", "template-start")], rng)
        e = g[g.kind == "template-endpoint"]
        row["endpoint_log_len_ratio"] = float(e.log_len_ratio.mean())
        row["endpoint_roundtrip_exact"] = float(e.roundtrip_exact.mean())
        rows.append(row)
    tt = pd.DataFrame(rows)
    tt.to_csv(out / "template_endpoints.csv", index=False)
    # code endpoints and record controls
    c = d[~d.kind.str.startswith("template")].copy()
    c["holds"] = np.where(c.kind == "code-endpoint", c.item_has_exposed.map(lambda x: "carries exposed" if x else "no exposed code"),
                          c.kind)
    rows = []
    for key, g in c.groupby(["challenger", "challenger_label", "source", "source_label", "kind", "holds", "exposure"]):
        row = dict(zip(["challenger", "challenger_label", "source", "source_label", "kind", "holds", "exposure"], key),
                   n=len(g))
        for m in ("repair_keeps_exposed", "repair_shows_withheld", "return_prob", "log_len_ratio"):
            row[m], row[m + "_lo"], row[m + "_hi"] = boot(g[m], rng)
        rows.append(row)
    cc = pd.DataFrame(rows)
    cc.to_csv(out / "code_endpoints.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    print("== template endpoints (base challengers)\n", tt.round(3).to_string(index=False))
    show = ["challenger", "challenger_label", "source", "source_label", "holds", "exposure", "n",
            "repair_keeps_exposed", "repair_keeps_exposed_lo", "repair_keeps_exposed_hi", "return_prob",
            "log_len_ratio"]
    print("\n== code endpoints\n", cc[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
