"""Experiment 2: full-code infilling, before (base) and after (fine-tuned) training.

For every twin record (exposed and withheld variant of each pair) and context erase rate r:
  * the entire code is erased; each non-code content token is erased independently with prob r
    (the same context masks are used for both twins, which share all non-code tokens),
  * initial prediction: one forward pass; per-token log p(true code token) over allowed tokens,
  * repairs: the shared sampler (confidence-ordered, one commit per call) fills every hole;
    one greedy repair with mask 0 and n_stochastic temperature-1 repairs with masks 0..n-1;
    exact code recovery = all code tokens equal the true ones.
Canvas matches training: [wrapper] + content + [EOS]; wrapper and EOS are fixed.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cyclic import adapters  # noqa: E402
from cyclic.sampler import bernoulli_mask, repair_many, rng_for  # noqa: E402

MANIFEST = HERE / "data/manifest_v1"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@torch.inference_mode()
def code_logprobs(ad, canvases, hole_lists, code_lists, max_batch=128):
    """Per-row list of log p(true token) at code positions, holes = code + context holes."""
    out = [None] * len(canvases)
    order = sorted(range(len(canvases)), key=lambda i: len(canvases[i]))
    for c in range(0, len(order), max_batch):
        chunk = order[c:c + max_batch]
        # group by exact length to avoid padding (no attention mask in the sampler path)
        by_len = {}
        for i in chunk:
            by_len.setdefault(len(canvases[i]), []).append(i)
        for length, idx in by_len.items():
            x = torch.tensor([canvases[i] for i in idx], device=ad.device)
            truth = x.clone()
            for r, i in enumerate(idx):
                x[r, hole_lists[i]] = ad.mask_id
            logits = ad.aligned_logits(x).float()
            logits[..., ~ad.allowed] = float("-inf")
            logp = torch.log_softmax(logits, -1)
            for r, i in enumerate(idx):
                pos = torch.tensor(code_lists[i], device=ad.device)
                out[i] = logp[r, pos, truth[r, pos]].tolist()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["llada", "dream"], required=True)
    ap.add_argument("--checkpoint", type=Path, default=None, help="full checkpoint dir or LoRA adapter dir")
    ap.add_argument("--label", required=True, help="e.g. base, full-step-01049")
    ap.add_argument("--design", choices=["pilot", "main"], default="main")
    ap.add_argument("--rates", default="0,0.3,0.5")
    ap.add_argument("--n-stochastic", default="8,4,4", help="temperature-1 repairs per record, one value per rate")
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--max-batch", type=int, default=192)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--debug-instruct", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    ad = adapters.load(args.model, debug_instruct=args.debug_instruct, checkpoint=args.checkpoint)
    design = json.loads((MANIFEST / f"design_{args.design}.json").read_text())
    pairs = [json.loads(line) for line in open(MANIFEST / "twins.jsonl")][:design["pairs"]]
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    rates = [float(r) for r in args.rates.split(",")]
    n_stoch = [int(n) for n in args.n_stochastic.split(",")]
    assert len(n_stoch) == len(rates), "--n-stochastic needs one value per rate"
    eos = ad.tokenizer.eos_token_id

    records = []
    for p in pairs:
        a = design["assignment"][p["pair_id"]]
        code_pos = [1 + i for i in p["tokens"][args.model]["code_positions"]]
        for v_index, v in enumerate(p["variants"]):
            ids = ad.canvas(ad.encode(v["text"])) + [eos]
            assert len(ids) == p["tokens"][args.model]["content_tokens"] + 2
            records.append(dict(pair_id=p["pair_id"], record_id=v["record_id"], variant=v_index,
                                exposed=v_index == a["exposed_variant"], exposure=a["exposure"],
                                split=design["detector_split"][p["pair_id"]], canvas=ids, code=code_pos,
                                context=[i for i in range(1, len(ids) - 1) if i not in code_pos],
                                code_tokens=len(code_pos)))
    rows = []
    for r, n_s in zip(rates, n_stoch):
        t0 = time.time()
        n_masks = max(1, n_s)
        # one context-mask list per pair, shared by both twins
        masks = {}
        for rec in records:
            if rec["pair_id"] not in masks:
                rng = rng_for("infill-context", args.design, rec["pair_id"], f"{r:.2f}")
                masks[rec["pair_id"]] = [bernoulli_mask(rng, rec["context"], r) for _ in range(n_masks)]
        holes = {(rec["record_id"], k): sorted(rec["code"] + masks[rec["pair_id"]][k])
                 for rec in records for k in range(n_masks)}
        # initial-prediction log-probs for every mask
        keys = list(holes)
        recmap = {rec["record_id"]: rec for rec in records}
        lp = code_logprobs(ad, [recmap[k[0]]["canvas"] for k in keys], [holes[k] for k in keys],
                           [recmap[k[0]]["code"] for k in keys], max_batch=args.max_batch)
        lp = dict(zip(keys, lp))
        # greedy repair with mask 0; stochastic repairs with masks 0..n-1
        g_keys = [(rec["record_id"], 0) for rec in records]
        g_out, g_nfe = repair_many(ad, [recmap[k[0]]["canvas"] for k in g_keys], [holes[k] for k in g_keys],
                                   temperature=0.0, max_batch=args.max_batch)
        s_keys = keys if n_s else []
        s_out, s_nfe = repair_many(ad, [recmap[k[0]]["canvas"] for k in s_keys], [holes[k] for k in s_keys],
                                   temperature=1.0, max_batch=args.max_batch,
                                   rngs=[rng_for("infill-draw", args.design, k[0], f"{r:.2f}", k[1])
                                         for k in s_keys]) if s_keys else ([], [])
        greedy = {k[0]: o for k, o in zip(g_keys, g_out)}
        stoch = {}
        for k, o in zip(s_keys, s_out):
            stoch.setdefault(k[0], []).append(o)
        for rec in records:
            truth = [rec["canvas"][i] for i in rec["code"]]
            per_mask_lp = [lp[(rec["record_id"], k)] for k in range(n_masks)]
            g = [greedy[rec["record_id"]][i] for i in rec["code"]]
            s = [[o[i] for i in rec["code"]] for o in stoch.get(rec["record_id"], [])]
            rows.append(dict(
                label=args.label, model=args.model, rate=r, **{k: rec[k] for k in (
                    "pair_id", "record_id", "variant", "exposed", "exposure", "split", "code_tokens")},
                mean_code_logprob=float(np.mean([np.mean(x) for x in per_mask_lp])),
                mean_code_logprob_mask0=float(np.mean(per_mask_lp[0])),
                token_logprobs_mask0=per_mask_lp[0],
                greedy_exact=g == truth, greedy_token_acc=float(np.mean([a == b for a, b in zip(g, truth)])),
                greedy_code=g,
                stochastic_exact=float(np.mean([x == truth for x in s])) if s else None,
                stochastic_any=any(x == truth for x in s) if s else None,
                stochastic_token_acc=float(np.mean([[a == b for a, b in zip(x, truth)] for x in s])) if s else None,
                context_holes=[len(masks[rec["pair_id"]][k]) for k in range(n_masks)]))
        print(f"rate {r}: {time.time() - t0:.1f}s, nfe greedy {sum(g_nfe)}, stochastic {sum(s_nfe)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    meta = dict(model=args.model, label=args.label, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                revision=ad.revision, design=args.design, rates=rates, n_stochastic=n_stoch,
                n_records=len(records), script_sha256=sha(__file__), seconds=time.time() - t_start)
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
