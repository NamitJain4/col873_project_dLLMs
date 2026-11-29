"""Fixes for the discrete adaptation of cyclic denoising (Verma et al., arXiv 2610.11670).

Diagnosis: in the image paper a partial noise level keeps information in every pixel, and repeated
partial noising/denoising flows to a basin whose size is an early memorisation signature. Absorbing-mask
noise is all-or-nothing per token, and greedy exact-return counts quantise away the graded signal. Two
replacements, both on the twin-record cohort (members = exposed twins, non-members = withheld twins):

  basin    Discrete basin profile. For mask rates r in RATES, M masks per rate over the record content
           (shared by both twins), one greedy confidence-ordered repair. Per record and rate: exact code
           return, fraction of code tokens restored, and the soft score = mean log p of the true code
           token at the moment it was filled. Basin area = mean code-token return over rates.
  soft     Continuous noise on the input embeddings: e_i = (1 - a) E[x_i] + a E[MASK] on every content
           token (a single global noise level, like the image setting). One forward per level a: log p of
           the true code tokens and argmax return. Then C soft cycles: x <- argmax(model(noised x)),
           tracking exact code residence across cycles.
  code_lp  Baseline: single forward, whole code masked, context intact (the strongest prior score).

Output: results/basin/<label>.jsonl, one row per record.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cyclic.sampler import rng_for  # noqa: E402
from mia import MANIFEST, Target, load_records  # noqa: E402

RATES = (0.1, 0.3, 0.5, 0.7, 0.9)
ALPHAS = (0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CYCLE_ALPHAS = (0.5, 0.7, 0.9)


def groups_by_len(lengths, bs):
    by = {}
    for k, L in enumerate(lengths):
        by.setdefault(L, []).append(k)
    for _, ks in sorted(by.items()):
        for c in range(0, len(ks), bs):
            yield ks[c:c + bs]


@torch.no_grad()
def repair_scored(ad, states, holes, bs):
    """Greedy confidence-ordered repair (one token per forward, highest top-prob hole first, ties to
    the lowest index; special tokens suppressed) that also records log p(original token) at the moment
    each hole is committed. Returns (repaired states, per-hole log p dicts)."""
    out, lps = [None] * len(states), [None] * len(states)
    for ks in groups_by_len([len(s) for s in states], bs):
        x = torch.tensor([states[k] for k in ks], device=ad.device)
        orig = x.clone()
        h = torch.zeros_like(x, dtype=torch.bool)
        for r, k in enumerate(ks):
            h[r, holes[k]] = True
        x[h] = ad.mask_id
        rec = [dict() for _ in ks]
        while h.any():
            lg = ad.aligned_logits(x).float()
            lg[..., ~ad.allowed] = -float("inf")
            lsm = lg.log_softmax(-1)
            top, arg = lsm.max(-1)
            conf = torch.where(h, top, torch.full_like(top, -float("inf")))
            best = conf.max(-1, keepdim=True).values
            idx = torch.arange(x.shape[1], device=x.device).expand_as(conf)
            pos = torch.where((conf == best) & h, idx, x.shape[1]).min(-1).values
            active = h.any(-1)
            rows = active.nonzero()[:, 0]
            p = pos[rows]
            x[rows, p] = arg[rows, p]
            true_lp = lsm[rows, p].gather(-1, orig[rows, p][:, None])[:, 0]
            for r, q, v in zip(rows.tolist(), p.tolist(), true_lp.tolist()):
                rec[r][q] = v
            h[rows, p] = False
        y = x.tolist()
        for r, k in enumerate(ks):
            out[k], lps[k] = y[r], rec[r]
    return out, lps


@torch.no_grad()
def soft_forward(ad, xs, alpha):
    """Embedding interpolation toward the mask embedding on positions 1..L-2 (wrapper and EOS clean)."""
    x = torch.tensor(xs, device=ad.device)
    emb = ad.model.get_input_embeddings()
    e = emb(x)
    em = emb(torch.tensor([ad.mask_id], device=ad.device))[0]
    w = torch.zeros(x.shape, device=ad.device, dtype=e.dtype)
    w[:, 1:-1] = alpha
    e = (1 - w[..., None]) * e + w[..., None] * em
    if ad.name == "dream":
        lg = ad.model(None, "full", None, inputs_embeds=e).logits
        lg = torch.cat([lg[:, :1], lg[:, :-1]], 1)
    else:
        lg = ad.model(input_ids=None, input_embeddings=e).logits
    lg = lg.float()
    lg[..., ~ad.allowed] = -float("inf")
    return lg.log_softmax(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["llada", "dream"], default="dream")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--masks", type=int, default=4)
    ap.add_argument("--cycles", type=int, default=8)
    ap.add_argument("--parts", default="code_lp,soft,basin")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/basin")
    args = ap.parse_args()
    t0 = time.time()
    T = Target(args.model, args.checkpoint)
    ad = T.ad
    design = json.loads((MANIFEST / "design_main.json").read_text())
    recs = load_records(T, design)
    if args.max_pairs:
        keep = sorted({r["pair_id"] for r in recs})[:args.max_pairs]
        recs = [r for r in recs if r["pair_id"] in keep]
    parts = set(args.parts.split(","))
    out = [dict() for _ in recs]
    bs = args.batch

    if "code_lp" in parts:
        for ks in groups_by_len([len(r["ids"]) for r in recs], bs):
            xs = []
            for k in ks:
                ids = list(recs[k]["ids"])
                for q in recs[k]["code"]:
                    ids[q] = ad.mask_id
                xs.append(ids)
            lg = ad.aligned_logits(torch.tensor(xs, device=ad.device)).float().log_softmax(-1)
            for r, k in enumerate(ks):
                c = recs[k]["code"]
                tgt = torch.tensor([recs[k]["ids"][q] for q in c], device=ad.device)
                out[k]["code_lp"] = lg[r, c].gather(-1, tgt[:, None])[:, 0].tolist()

    if "soft" in parts:
        for k in range(len(recs)):
            out[k]["soft_lp"], out[k]["soft_ret"], out[k]["soft_cyc"] = {}, {}, {}
        for ks in groups_by_len([len(r["ids"]) for r in recs], bs):
            orig = [recs[k]["ids"] for k in ks]
            for a in ALPHAS:
                lsm = soft_forward(ad, orig, a)
                for r, k in enumerate(ks):
                    c = recs[k]["code"]
                    tgt = torch.tensor([orig[r][q] for q in c], device=ad.device)
                    out[k]["soft_lp"][str(a)] = lsm[r, c].gather(-1, tgt[:, None])[:, 0].mean().item()
                    out[k]["soft_ret"][str(a)] = float((lsm[r, c].argmax(-1) == tgt).float().mean())
            for a in CYCLE_ALPHAS:
                cur = [list(s) for s in orig]
                hist = [[] for _ in ks]
                for _ in range(args.cycles):
                    arg = soft_forward(ad, cur, a).argmax(-1).tolist()
                    for r in range(len(ks)):
                        L = len(cur[r])
                        cur[r] = [cur[r][0]] + arg[r][1:L - 1] + [cur[r][-1]]
                        c = recs[ks[r]]["code"]
                        hist[r].append(float(np.mean([cur[r][q] == orig[r][q] for q in c])))
                for r, k in enumerate(ks):
                    out[k]["soft_cyc"][str(a)] = hist[r]

    if "basin" in parts:
        jobs = []
        for k, rcd in enumerate(recs):
            content = list(range(1, len(rcd["ids"]) - 1))
            for rate in RATES:
                for m in range(args.masks):
                    rng = rng_for("basin-mask", rcd["pair_id"], rate, m)
                    sel = [p for p, u in zip(content, rng.random(len(content))) if u < rate]
                    if not sel:
                        sel = [content[int(rng.integers(len(content)))]]
                    jobs.append((k, rate, m, sel))
        states, lps = repair_scored(ad, [recs[j[0]]["ids"] for j in jobs], [j[3] for j in jobs], bs)
        for k in range(len(recs)):
            out[k]["basin"] = {str(r): [] for r in RATES}
        for (k, rate, m, sel), y, lp in zip(jobs, states, lps):
            c, ids = recs[k]["code"], recs[k]["ids"]
            hit = [y[q] == ids[q] for q in c]
            masked_code = [q for q in c if q in lp]
            out[k]["basin"][str(rate)].append(dict(
                exact=all(hit), tok=float(np.mean(hit)), n_code_masked=len(masked_code),
                soft=float(np.mean([lp[q] for q in masked_code])) if masked_code else None,
                ctx=float(np.mean([y[q] == ids[q] for q in sel]))))

    od = args.out_dir
    od.mkdir(parents=True, exist_ok=True)
    with open(od / f"{args.label}.jsonl", "w") as fh:
        for r, f in zip(recs, out):
            row = {k: r[k] for k in ("pair_id", "record_id", "member", "exposure", "split")}
            fh.write(json.dumps(dict(row, **f)) + "\n")
    meta = dict(model=args.model, label=args.label, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                revision=T.revision, rates=RATES, alphas=ALPHAS, cycle_alphas=CYCLE_ALPHAS, masks=args.masks,
                cycles=args.cycles, parts=sorted(parts), n_records=len(recs), seconds=time.time() - t0)
    (od / f"{args.label}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
