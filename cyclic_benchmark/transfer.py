"""Follow-up 3: does stability transfer between models?

Endpoints produced by one model are decoded to text, retokenized by another model, and challenged there
with independent (reset) repairs, as in Experiment 1. Two kinds of endpoint:
  template   base-model chain endpoints from Experiment 1 (greedy, p = 0.5, 50 cycles), with their starts
             as the control (shared WikiText cohort and each model's generated cohort)
  code       fine-tuned chain endpoints from the passage-geometry wrong-twin runs (withheld-twin start,
             50 cycles, 16x and 32x strata), which usually carry the exposed code; the original exposed
             and withheld records are the controls
Per (item, challenger): retokenized length (and log ratio to the source length), the probability that a
repair returns exactly to the item (20 masks, p = 0.5, greedy, nonempty masks), the fraction of erased
tokens restored, and for code items whether the decoded repair still contains the exposed / withheld code.
Challenge masks are keyed by item and challenger family, so base / full / LoRA challengers of one family
share masks.

  python transfer.py --build-items
  python transfer.py --challenger dream --checkpoint ... --label full4ep-step-04196
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "results/transfer"
MANIFEST = HERE / "data/manifest_v1"
CODE_LABELS = ("full4ep-step-04196", "lora4ep-step-04196")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tokenizer(name):
    from transformers import AutoTokenizer
    from cyclic.adapters import MODELS, resolve_revision
    return AutoTokenizer.from_pretrained(MODELS[name]["repo"], revision=resolve_revision(name), trust_remote_code=True)


def build_items():
    design = json.loads((MANIFEST / "design_main.json").read_text())
    twins = {json.loads(l)["pair_id"]: json.loads(l) for l in open(MANIFEST / "twins.jsonl")}
    items = []
    for src in ("llada", "dream"):
        tok = tokenizer(src)
        dec = lambda ids: tok.decode(ids, clean_up_tokenization_spaces=False)  # noqa: E731
        sdir = HERE / "results/stability" / src
        starts = {(s["cohort"], s["id"]): s for s in json.loads((sdir / "starts.json").read_text())}
        for line in open(sdir / "trajectories.jsonl"):
            t = json.loads(line)
            if t["condition"] != "p0.50":
                continue
            s = starts[(t["cohort"], t["id"])]
            for kind, ids in (("template-start", s["start"]), ("template-endpoint", t["states"][-1])):
                items.append(dict(item_id=f"{src}/{t['cohort']}/{t['id']}/{kind}", kind=kind, source=src,
                                  source_label="base", cohort=t["cohort"], eos=False, text=dec(ids[1:]),
                                  source_tokens=len(ids) - 1))
        for label in CODE_LABELS:
            wdir = HERE / "results/wrong_twin" / src
            rows = [json.loads(l) for l in open(wdir / f"{label}_passage_p0.50.jsonl")]
            chain = [r for r in rows if r["arm"] == "chain"]  # job order
            z = np.load(wdir / f"{label}_passage_p0.50_states.npz")
            C = len(chain[0]["holes"])
            offs = np.concatenate([[0], np.cumsum(z["lengths"].astype(np.int64) * C)])
            for j, r in enumerate(chain):
                if r["start"] != "withheld" or r["exposure"] not in (16, 32):
                    continue
                L = int(z["lengths"][j])
                st = z["chain_states"][offs[j]:offs[j + 1]].reshape(C, L)
                end = st[-1].tolist()
                p = twins[r["pair_id"]]
                a = design["assignment"][r["pair_id"]]
                items.append(dict(item_id=f"{src}/{label}/{r['pair_id']}/code-endpoint", kind="code-endpoint",
                                  source=src, source_label=label, pair_id=r["pair_id"], exposure=r["exposure"],
                                  eos=True, text=dec(end[1:-1]), source_tokens=L - 2,
                                  source_holds_exposed=bool(r["hit_exposed"][-1]),
                                  code_exposed=p["variants"][a["exposed_variant"]]["code"],
                                  code_withheld=p["variants"][1 - a["exposed_variant"]]["code"]))
    # controls: the original records of the same pairs (source-independent text)
    pids = sorted({it["pair_id"] for it in items if it["kind"] == "code-endpoint"})
    for pid in pids:
        p = twins[pid]
        a = design["assignment"][pid]
        for role, v in (("exposed", a["exposed_variant"]), ("withheld", 1 - a["exposed_variant"])):
            items.append(dict(item_id=f"manifest/{pid}/record-{role}", kind=f"record-{role}", source="manifest",
                              source_label="manifest", pair_id=pid, exposure=a["exposure"], eos=True,
                              text=p["variants"][v]["text"], source_tokens=None,
                              code_exposed=p["variants"][a["exposed_variant"]]["code"],
                              code_withheld=p["variants"][1 - a["exposed_variant"]]["code"]))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(pd.DataFrame(items).groupby(["source", "source_label", "kind"]).size().to_string())


def challenge(args):
    from cyclic import adapters
    from cyclic.sampler import bernoulli_mask, repair_many, rng_for
    t0 = time.time()
    ad = adapters.load(args.challenger, checkpoint=args.checkpoint)
    eos = ad.tokenizer.eos_token_id
    items = [json.loads(l) for l in open(OUT / "items.jsonl")]
    if args.label != "base":  # fine-tuned challengers: only the code endpoints and their controls
        items = [it for it in items if not it["kind"].startswith("template")]
    if args.max_items:
        items = items[:args.max_items]
    canv, masks, owner = [], [], []
    for k, it in enumerate(items):
        ids = ad.encode(it["text"])
        c = [ad.wrapper_id] + ids + ([eos] if it["eos"] else [])
        it["canvas"] = c
        editable = list(range(1, len(ids) + 1))
        rng = rng_for("transfer-mask", it["item_id"], args.challenger, f"{args.p:.2f}")
        ms = [bernoulli_mask(rng, editable, args.p) for _ in range(args.n_masks)]
        it["masks"] = ms
        for m in ms:
            canv.append(c)
            masks.append(m)
            owner.append(k)
    rep, nfe = repair_many(ad, canv, masks, temperature=0.0, max_batch=args.max_batch)
    decoded = {}

    def text_of(s, it):
        key = tuple(s)
        if key not in decoded:
            decoded[key] = ad.decode(s[1:-1] if it["eos"] else s[1:])
        return decoded[key]
    per = {}
    for (k, m, y, n) in zip(owner, masks, rep, nfe):
        per.setdefault(k, []).append((m, y, n))
    out_dir = OUT / args.challenger
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.label}.jsonl", "w") as f:
        for k, it in enumerate(items):
            c = it["canvas"]
            ret, restored, hits_e, hits_w = [], [], [], []
            for m, y, n in per[k]:
                if not m:
                    continue
                ret.append(y == c)
                restored.append(float(np.mean([y[i] == c[i] for i in m])))
                if "code_exposed" in it:
                    t = text_of(y, it)
                    hits_e.append(it["code_exposed"] in t)
                    hits_w.append(it["code_withheld"] in t)
            row = {k2: v for k2, v in it.items() if k2 not in ("canvas", "masks")}
            row.update(challenger=args.challenger, challenger_label=args.label, n_tokens=len(c) - 1 - int(it["eos"]),
                       roundtrip_exact=ad.decode(ad.encode(it["text"])) == it["text"],
                       n_masks=len(ret), return_prob=float(np.mean(ret)) if ret else None,
                       restored=float(np.mean(restored)) if restored else None,
                       nfe=int(sum(x[2] for x in per[k])))
            if "code_exposed" in it:
                row.update(item_has_exposed=it["code_exposed"] in it["text"],
                           item_has_withheld=it["code_withheld"] in it["text"],
                           repair_keeps_exposed=float(np.mean(hits_e)) if hits_e else None,
                           repair_shows_withheld=float(np.mean(hits_w)) if hits_w else None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = dict(challenger=args.challenger, label=args.label, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                revision=ad.revision, n_items=len(items), n_masks=args.n_masks, p=args.p, max_batch=args.max_batch,
                nfe=int(sum(nfe)), items_sha256=sha(OUT / "items.jsonl"), script_sha256=sha(__file__),
                seconds=time.time() - t0)
    (out_dir / f"{args.label}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-items", action="store_true")
    ap.add_argument("--challenger", choices=["llada", "dream"])
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--label", default="base")
    ap.add_argument("--n-masks", type=int, default=20)
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--max-batch", type=int, default=256)
    ap.add_argument("--max-items", type=int, default=0, help="debug")
    args = ap.parse_args()
    if args.build_items:
        build_items()
    else:
        challenge(args)


if __name__ == "__main__":
    main()
