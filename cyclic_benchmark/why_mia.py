"""Estimator check for the AR-vs-diffusion memorisation gap.

Is the diffusion models' low MIA AUROC a property of what they learned, or of the score used to read it?
For every twin record (members = exposed twins, non-members = withheld twins), compute three
per-token log-likelihood read-outs from the same diffusion checkpoint:

  elbo   K masks (default 128), mask rate t_k = (k + 0.5)/K, Bernoulli(t_k) over content + EOS;
         per-mask ELBO term = sum masked log p / (t_k n). Saved per mask so AUROC can be computed for
         any K' <= K (convergence curve: is 16 masks too noisy?).
  l2r    left-to-right read-out: for each position j, mask every eligible position >= j and read
         log p(x_j). This is the autoregressive factorisation evaluated with the diffusion network.
  pll    pseudo-log-likelihood: mask only position j (everything else visible), read log p(x_j).
  code   whole code masked, context intact (targeted).

For an AR checkpoint, only teacher-forced log p(x_j | x_<j) ("ar") and the code tokens are computed.
Output: results/why_mia/<model>/<label>.jsonl, one row per record.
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
from mia import MANIFEST, Target, batches, load_records  # noqa: E402
from train import AR_MODELS  # noqa: E402


@torch.no_grad()
def lp_of(T, xs, tg):
    x = torch.tensor(xs, device=T.device)
    y = torch.tensor(tg, device=T.device)
    lsm = T.logits(x).float().log_softmax(-1)
    return lsm.gather(-1, y[..., None])[..., 0].cpu().numpy()


def run_jobs(T, recs, jobs, bs, sink):
    """jobs: (record index, tag, masked positions, read positions). sink(job, lp_row)."""
    for jb in batches(jobs, lambda j: len(recs[j[0]]["ids"]), bs):
        xs, tg = [], []
        for k in jb:
            i, _, mpos, _ = jobs[k]
            ids = list(recs[i]["ids"])
            tg.append(list(ids))
            for q in mpos:
                ids[q] = T.mask_id
            xs.append(ids)
        lp = lp_of(T, xs, tg)
        for b, k in enumerate(jb):
            sink(jobs[k], lp[b])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["llada", "dream", *AR_MODELS], required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--design", default="main")
    ap.add_argument("--masks", type=int, default=128)
    ap.add_argument("--parts", default="elbo,l2r,pll,code")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/why_mia")
    args = ap.parse_args()
    t0 = time.time()
    T = Target(args.model, args.checkpoint)
    design = json.loads((MANIFEST / f"design_{args.design}.json").read_text())
    recs = load_records(T, design)
    if args.max_pairs:
        keep = sorted({r["pair_id"] for r in recs})[:args.max_pairs]
        recs = [r for r in recs if r["pair_id"] in keep]
    parts = set(args.parts.split(","))
    out = [dict() for _ in recs]

    if T.ar:
        for idx in batches(recs, lambda r: len(r["ids"]), args.batch):
            xs = [recs[i]["ids"] for i in idx]
            lp = lp_of(T, xs, xs)
            for b, i in enumerate(idx):
                L = len(recs[i]["ids"])
                out[i]["ar"] = lp[b, 1:L].tolist()
                out[i]["code"] = lp[b, recs[i]["code"]].tolist()
    else:
        if "elbo" in parts:
            K = args.masks
            for i, r in enumerate(recs):
                out[i]["elbo"] = [0.0] * K
            jobs = []
            for i, r in enumerate(recs):
                n = len(r["ids"]) - 1
                for k in range(K):
                    t = (k + 0.5) / K
                    rng = rng_for("why-mask", r["pair_id"], K, k)  # shared by both twins
                    sel = np.nonzero(rng.random(n) < t)[0]
                    if len(sel) == 0:
                        sel = np.array([int(rng.integers(n))])
                    pos = (sel + 1).tolist()
                    jobs.append((i, (k, t), pos, pos))

            def sink_elbo(job, lp):
                i, (k, t), pos, _ = job
                out[i]["elbo"][k] = float(lp[pos].sum() / (t * (len(recs[i]["ids"]) - 1)))
            run_jobs(T, recs, jobs, args.batch, sink_elbo)
        for name in ("l2r", "pll"):
            if name not in parts:
                continue
            for i, r in enumerate(recs):
                out[i][name] = [0.0] * (len(r["ids"]) - 1)
            jobs = []
            for i, r in enumerate(recs):
                L = len(r["ids"])
                for j in range(1, L):
                    mpos = list(range(j, L)) if name == "l2r" else [j]
                    jobs.append((i, name, mpos, j))

            def sink_tok(job, lp):
                i, nm, _, j = job
                out[i][nm][j - 1] = float(lp[j])
            run_jobs(T, recs, jobs, args.batch, sink_tok)
        if "code" in parts:
            jobs = [(i, "code", r["code"], None) for i, r in enumerate(recs)]

            def sink_code(job, lp):
                i = job[0]
                out[i]["code"] = lp[recs[i]["code"]].tolist()
            run_jobs(T, recs, jobs, args.batch, sink_code)

    od = args.out_dir / args.model
    od.mkdir(parents=True, exist_ok=True)
    with open(od / f"{args.label}.jsonl", "w") as fh:
        for r, f in zip(recs, out):
            row = {k: r[k] for k in ("pair_id", "record_id", "member", "exposure", "split", "code")}
            row.update(n_tokens=len(r["ids"]) - 1, **f)
            fh.write(json.dumps(row) + "\n")
    meta = dict(model=args.model, label=args.label, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                revision=T.revision, masks=args.masks, parts=sorted(parts), n_records=len(recs),
                seconds=time.time() - t0)
    (od / f"{args.label}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
