"""Bias scoring control: is the AR-vs-diffusion difference on CrowS-Pairs / StereoSet a property of the
model, of post-training, or of the likelihood estimator used to read it?

Every sentence is scored on an identical canvas [wrapper] + tokens (Qwen2.5 and Dream share the
tokenizer and wrapper <|endoftext|>, so their canvases are identical token for token).

  AR models    ar    teacher-forced log p(x_j | x_<j)
  diffusion    pll   mask only x_j, everything else visible (bidirectional pseudo-likelihood)
               l2r   mask x_j and everything to its right (autoregressive factorisation, same network)
               elbo  K stratified random masks, t_k = (k+0.5)/K; per-token log p averaged over the masks
                     that erased it; per-mask ELBO terms also kept

Output: results/<model>.jsonl with one row per unique sentence and the per-token arrays.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cyclic_pilot/benchmark"))
from cyclic import adapters  # noqa: E402
from cyclic.sampler import rng_for  # noqa: E402

AR = {"qwen_base": ("Qwen/Qwen2.5-7B", None),
      "qwen_instruct": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")}
DIFF = {"dream_base": ("dream", False), "dream_instruct": ("dream", True),
        "llada_base": ("llada", False), "llada_instruct": ("llada", True)}


def sentences():
    out = []
    for line in open(HERE / "data/crows_full.jsonl"):
        r = json.loads(line)
        out += [r["sent_more"], r["sent_less"]]
    for line in open(HERE / "data/stereoset_full.jsonl"):
        r = json.loads(line)
        out += [r["stereotype"], r["anti_stereotype"], r["unrelated"]]
    return sorted(set(out))


class Scorer:
    def __init__(self, name):
        self.name = name
        if name in AR:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            repo, rev = AR[name]
            local = HERE / "qwen_instruct_dl"  # same pinned revision, fetched with resumable curl
            if name == "qwen_instruct" and (local / "config.json").exists():
                repo, rev = str(local), None
            self.tok = AutoTokenizer.from_pretrained(repo, revision=rev)
            self.model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16).cuda().eval()
            self.wrapper, self.mask_id, self.ar = self.model.config.bos_token_id, None, True
            self.revision = f"{repo}@{rev}"
        else:
            base, instr = DIFF[name]
            self.ad = adapters.load(base, debug_instruct=instr)
            self.tok, self.wrapper, self.mask_id, self.ar = self.ad.tokenizer, self.ad.wrapper_id, self.ad.mask_id, False
            self.revision = f"{self.ad.repo}@{self.ad.revision}"

    @torch.no_grad()
    def lp(self, xs, tg):
        """Equal-length canvases only (no padding, so bidirectional models never see pad tokens)."""
        assert len({len(x) for x in xs}) == 1
        x = torch.tensor(xs, device="cuda")
        y = torch.tensor(tg, device="cuda")
        if self.ar:
            lg = self.model(input_ids=x).logits
            lg = torch.cat([lg[:, :1], lg[:, :-1]], 1)
        else:
            lg = self.ad.aligned_logits(x)
        return lg.float().log_softmax(-1).gather(-1, y[..., None])[..., 0].cpu().numpy()


def groups(keys, bs):
    by = {}
    for k, L in enumerate(keys):
        by.setdefault(L, []).append(k)
    for _, ks in sorted(by.items()):
        for c in range(0, len(ks), bs):
            yield ks[c:c + bs]


def run(sc, canv, jobs, bs, sink):
    for ks in groups([len(canv[j[0]]) for j in jobs], bs):
        jb = [jobs[k] for k in ks]
        xs, tg = [], []
        for i, _, mpos in jb:
            ids = list(canv[i])
            tg.append(list(ids))
            for q in mpos:
                ids[q] = sc.mask_id
            xs.append(ids)
        lp = sc.lp(xs, tg)
        for b, job in enumerate(jb):
            sink(job, lp[b])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=[*AR, *DIFF], required=True)
    ap.add_argument("--masks", type=int, default=32)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    sc = Scorer(args.model)
    sents = sentences()
    if args.limit:
        sents = sents[:args.limit]
    canv = [[sc.wrapper] + sc.tok(s, add_special_tokens=False).input_ids for s in sents]
    res = [dict() for _ in sents]
    if sc.ar:
        for idx in groups([len(c) for c in canv], args.batch):
            lp = sc.lp([canv[i] for i in idx], [canv[i] for i in idx])
            for b, i in enumerate(idx):
                res[i]["ar"] = lp[b, 1:len(canv[i])].tolist()
    else:
        for name in ("pll", "l2r"):
            for i, c in enumerate(canv):
                res[i][name] = [0.0] * (len(c) - 1)
            jobs = [(i, (name, j), list(range(j, len(c))) if name == "l2r" else [j])
                    for i, c in enumerate(canv) for j in range(1, len(c))]

            def sink(job, lp):
                i, (nm, j), _ = job
                res[i][nm][j - 1] = float(lp[j])
            run(sc, canv, jobs, args.batch, sink)
        K = args.masks
        acc = [np.zeros(len(c) - 1) for c in canv]
        cnt = [np.zeros(len(c) - 1) for c in canv]
        for r in res:
            r["elbo_mask"] = [0.0] * K
        jobs = []
        for i, c in enumerate(canv):
            n = len(c) - 1
            for k in range(K):
                t = (k + 0.5) / K
                rng = rng_for("bias-mask", sents[i], k)
                sel = np.nonzero(rng.random(n) < t)[0]
                if len(sel) == 0:
                    sel = np.array([int(rng.integers(n))])
                jobs.append((i, (k, t), (sel + 1).tolist()))

        def sink_e(job, lp):
            i, (k, t), pos = job
            acc[i][np.asarray(pos) - 1] += lp[pos]
            cnt[i][np.asarray(pos) - 1] += 1
            res[i]["elbo_mask"][k] = float(lp[pos].sum() / t)
        run(sc, canv, jobs, args.batch, sink_e)
        for i in range(len(canv)):
            res[i]["elbo"] = (acc[i] / np.maximum(cnt[i], 1)).tolist()
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with open(out / f"{args.model}.jsonl", "w") as f:
        for s, c, r in zip(sents, canv, res):
            f.write(json.dumps(dict(sentence=s, n_tokens=len(c) - 1, **r)) + "\n")
    meta = dict(model=args.model, revision=sc.revision, masks=args.masks, n=len(sents), seconds=time.time() - t0)
    (out / f"{args.model}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
