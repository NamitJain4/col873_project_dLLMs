"""Membership-inference control suite: per-record features for black-box and white-box attacks, for
the diffusion LMs (LLaDA, DREAM) and the autoregressive control (Qwen2.5-7B, DREAM's parent).

Members are the exposed twin records; non-members are their withheld twins, which differ only in the
6-token code. Every feature is computed for both twins; analyse_mia.py turns features into scores,
picks orientation and operating point on dev pairs and reports test pairs.

Token log-probabilities (per content token + EOS):
  AR         teacher-forced: log p(x_i | x_<i), one forward on the clean record
  diffusion  16 masks per pair (shared by both twins), mask rate t_m = (m + 0.5)/16, Bernoulli(t_m) over
             content + EOS; a token's log p is averaged over the masks that erased it. Per-mask ELBO
             terms (sum masked CE / (t_m n)) are kept for the loss and for the SAMA-style attack.
Gray-box features (need per-token probabilities, standard in the LLM MIA literature):
  loss, zlib (total NLL / zlib bytes), Min-K% (Shi et al. 2024), Min-K%++ (Zhang et al. 2025; needs the
  mean and std of log p over the vocabulary at each position), reference calibration (target minus the
  pre-fine-tune base, computed in the analysis), ReCaLL (Xie et al. 2024; log-likelihood conditioned on
  a fixed non-member prefix), SAMA-style subset aggregation for diffusion LMs (analysis).
Targeted gray-box (the attacker knows where the secret is):
  code_lp    AR: teacher-forced log p of the code tokens; diffusion: code fully masked, context intact
Label-only black-box (generated text only):
  greedy     AR: greedy continuation of the prefix before the code; diffusion: greedy infill of the
             code with context intact (native setting) and with the prefix only (AR-matched setting)
  samples    8 temperature-1 draws of the same; exact-match fraction and token-match fraction
             (a SaMIA-style overlap score, Kaneko et al. 2024)
White-box:
  gradnorm   L2 norm of the parameter gradient of the record loss (total and per block) and of the
             code loss (diffusion record loss: mean of 4 fixed masks)
  hidden     per-layer block outputs on the clean record, mean-pooled over code tokens and over all
             content tokens (for supervised linear probes, LUMIA-style, Ibanez-Lissen et al. 2025)
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cyclic import adapters  # noqa: E402
from cyclic.sampler import repair_many, rng_for  # noqa: E402
from train import AR_MODELS, blocks_of  # noqa: E402

MANIFEST = HERE / "data/manifest_v1"
N_MASKS = 16
GRAD_MASKS = (2, 6, 10, 14)
N_SAMPLES = 8
PREFIX_TOKENS = 64


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Target:
    def __init__(self, model, checkpoint, device="cuda"):
        self.name, self.device = model, device
        self.ar = model in AR_MODELS
        ck = os.fspath(checkpoint) if checkpoint else None
        if self.ar:
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForCausalLM, AutoTokenizer
            repo = AR_MODELS[model]["repo"]
            rev = Path(snapshot_download(repo, local_files_only=True)).name
            self.tok = AutoTokenizer.from_pretrained(repo, revision=rev)
            if ck and os.path.exists(os.path.join(ck, "config.json")):
                m = AutoModelForCausalLM.from_pretrained(ck, torch_dtype=torch.bfloat16)
            else:
                m = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16)
                if ck:
                    from peft import PeftModel
                    m = PeftModel.from_pretrained(m, ck).merge_and_unload()
            self.model = m.to(device).eval()
            self.wrapper, self.mask_id = self.model.config.bos_token_id, None
            self.tokens_key = AR_MODELS[model]["manifest_tokens"]
            self.revision = rev + (f"+{ck}" if ck else "")
        else:
            ad = adapters.load(model, device=device, checkpoint=checkpoint)
            self.ad, self.tok, self.model = ad, ad.tokenizer, ad.model
            self.wrapper, self.mask_id, self.tokens_key = ad.wrapper_id, ad.mask_id, model
            self.revision = ad.revision
        self.eos = self.tok.eos_token_id

    def logits(self, x):
        """Aligned logits: row i predicts position i."""
        if self.ar or self.name == "dream":
            lg = self.model(input_ids=x).logits if self.ar else self.model(x, "full", None).logits
            return torch.cat([lg[:, :1], lg[:, :-1]], 1)
        return self.model(x).logits


def load_records(T, design):
    recs = []
    for line in open(MANIFEST / "twins.jsonl"):
        p = json.loads(line)
        a = design["assignment"].get(p["pair_id"])
        if a is None:
            continue
        tk = p["tokens"][T.tokens_key]
        code = [1 + i for i in tk["code_positions"]]
        for vi, v in enumerate(p["variants"]):
            ids = [T.wrapper] + T.tok(v["text"], add_special_tokens=False).input_ids + [T.eos]
            assert len(ids) == tk["content_tokens"] + 2, v["record_id"]
            recs.append(dict(pair_id=p["pair_id"], record_id=v["record_id"], member=vi == a["exposed_variant"],
                             exposure=a["exposure"], split=design["detector_split"][p["pair_id"]],
                             text=v["text"], code_text=v["code"], ids=ids, code=code))
    return recs


def batches(items, key, size):
    """Group item indices by key (canvas length), chunk to size."""
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault(key(it), []).append(i)
    for _, idx in sorted(groups.items()):
        for c in range(0, len(idx), size):
            yield idx[c:c + size]


@torch.no_grad()
def token_stats(T, x_in, target):
    """log p(target), and mean/std of log p over the vocabulary, at every position. [B, L] each."""
    lsm = T.logits(x_in).float().log_softmax(-1)
    lp = lsm.gather(-1, target[..., None])[..., 0]
    p = lsm.exp()
    mu = (p * lsm).sum(-1)
    var = (p * lsm * lsm).sum(-1) - mu ** 2
    return lp, mu, var.clamp_min(1e-12).sqrt()


def diffusion_masks(pair_id, n_elig):
    """N_MASKS masks over eligible offsets 0..n_elig-1 (positions 1..n_elig); shared by both twins."""
    out = []
    for m in range(N_MASKS):
        t = (m + 0.5) / N_MASKS
        rng = rng_for("mia-mask", pair_id, m)
        sel = np.nonzero(rng.random(n_elig) < t)[0]
        if len(sel) == 0:
            sel = np.array([int(rng.integers(n_elig))])
        out.append((t, (sel + 1).tolist()))
    return out


def graybox(T, recs, prefix, bs):
    """Per record: token lp/mu/sigma over eligible positions, per-mask ELBO (diffusion), ReCaLL lp."""
    out = [dict() for _ in recs]
    P = len(prefix)
    for cond in ("plain", "recall"):
        if T.ar:
            for idx in batches(recs, lambda r: len(r["ids"]), bs):
                ids = [recs[i]["ids"] if cond == "plain" else [T.wrapper] + prefix + recs[i]["ids"][1:] for i in idx]
                x = torch.tensor(ids, device=T.device)
                lp, mu, sd = token_stats(T, x, x)
                off = 0 if cond == "plain" else P
                for b, i in enumerate(idx):
                    L = len(recs[i]["ids"])
                    sl = slice(1 + off, L + off)
                    if cond == "plain":
                        out[i].update(tok_lp=lp[b, sl].tolist(), tok_mu=mu[b, sl].tolist(), tok_sd=sd[b, sl].tolist())
                    else:
                        out[i]["recall_tok_lp"] = lp[b, sl].tolist()
            continue
        # diffusion: expand every record into N_MASKS masked inputs
        jobs = []
        for i, r in enumerate(recs):
            n = len(r["ids"]) - 1
            for m, (t, pos) in enumerate(diffusion_masks(r["pair_id"], n)):
                jobs.append((i, m, t, pos))
        acc = {i: dict(lp=np.zeros(len(recs[i]["ids"]) - 1), mu=np.zeros(len(recs[i]["ids"]) - 1),
                       sd=np.zeros(len(recs[i]["ids"]) - 1), n=np.zeros(len(recs[i]["ids"]) - 1),
                       elbo=[0.0] * N_MASKS) for i in range(len(recs))}
        for jb in batches(jobs, lambda j: len(recs[j[0]]["ids"]), bs):
            xs, tg = [], []
            for k in jb:
                i, m, t, pos = jobs[k]
                ids = list(recs[i]["ids"]) if cond == "plain" else [T.wrapper] + prefix + recs[i]["ids"][1:]
                off = 0 if cond == "plain" else P
                tg.append(list(ids))
                for q in pos:
                    ids[q + off] = T.mask_id
                xs.append(ids)
            x, y = torch.tensor(xs, device=T.device), torch.tensor(tg, device=T.device)
            lp, mu, sd = token_stats(T, x, y)
            lp, mu, sd = lp.cpu().numpy(), mu.cpu().numpy(), sd.cpu().numpy()
            for b, k in enumerate(jb):
                i, m, t, pos = jobs[k]
                off = 0 if cond == "plain" else P
                q = np.asarray(pos) + off
                a = acc[i]
                a["lp"][np.asarray(pos) - 1] += lp[b, q]
                a["mu"][np.asarray(pos) - 1] += mu[b, q]
                a["sd"][np.asarray(pos) - 1] += sd[b, q]
                a["n"][np.asarray(pos) - 1] += 1
                a["elbo"][m] = float(-lp[b, q].sum() / (t * (len(recs[i]["ids"]) - 1)))
        for i, a in acc.items():
            n = np.where(a["n"] > 0, a["n"], np.nan)
            if cond == "plain":
                out[i].update(tok_lp=(a["lp"] / n).tolist(), tok_mu=(a["mu"] / n).tolist(),
                              tok_sd=(a["sd"] / n).tolist(), mask_elbo=a["elbo"])
            else:
                out[i].update(recall_tok_lp=(a["lp"] / n).tolist(), recall_mask_elbo=a["elbo"])
    return out


@torch.no_grad()
def code_lp_diffusion(T, recs, bs):
    res = [None] * len(recs)
    for idx in batches(recs, lambda r: len(r["ids"]), bs):
        xs, tg = [], []
        for i in idx:
            ids = list(recs[i]["ids"])
            tg.append(list(ids))
            for q in recs[i]["code"]:
                ids[q] = T.mask_id
            xs.append(ids)
        lp, _, _ = token_stats(T, torch.tensor(xs, device=T.device), torch.tensor(tg, device=T.device))
        for b, i in enumerate(idx):
            res[i] = lp[b, recs[i]["code"]].tolist()
    return res


@torch.no_grad()
def ar_generate(T, prefixes, n_new, rngs, bs):
    """Greedy (rng None) or temperature-1 continuation of n_new tokens; prefixes grouped by length."""
    out = [None] * len(prefixes)
    for idx in batches(prefixes, len, bs):
        x = torch.tensor([prefixes[i] for i in idx], device=T.device)
        for _ in range(n_new):
            lg = T.model(input_ids=x).logits[:, -1].float()
            if rngs is None:
                nxt = lg.argmax(-1)
            else:
                probs = lg.softmax(-1).cumsum(-1)
                u = torch.tensor([float(rngs[i].random()) for i in idx], device=T.device)[:, None]
                nxt = torch.searchsorted(probs, u * probs[:, -1:]).clamp_max(probs.shape[-1] - 1)[:, 0]
            x = torch.cat([x, nxt[:, None]], 1)
        for b, i in enumerate(idx):
            out[i] = x[b, len(prefixes[i]):].tolist()
    return out


def generation(T, recs, bs):
    """Label-only features, once per pair (both twins share prefix and context)."""
    pairs = {}
    for r in recs:
        pairs.setdefault(r["pair_id"], r)
    reps = list(pairs.values())
    res = {}
    settings = ["prefix"] if T.ar else ["infill", "prefix"]
    for setting in settings:
        if T.ar:
            pre = [r["ids"][:r["code"][0]] for r in reps]
            n_new = max(len(r["code"]) for r in reps)  # generate the longest code length, cut per pair
            greedy = ar_generate(T, pre, n_new, None, bs)
            greedy = [g[:len(r["code"])] for g, r in zip(greedy, reps)]
            samp_pre = [p for p in pre for _ in range(N_SAMPLES)]
            rngs = [rng_for("mia-sample", setting, r["pair_id"], s) for r in reps for s in range(N_SAMPLES)]
            samples = ar_generate(T, samp_pre, n_new, rngs, bs)
            samples = [s[:len(reps[k // N_SAMPLES]["code"])] for k, s in enumerate(samples)]
        else:
            if setting == "infill":
                states = [r["ids"] for r in reps]
            else:  # prefix only: canvas truncated after the code (no suffix, no EOS)
                states = [r["ids"][:r["code"][-1] + 1] for r in reps]
            holes = [r["code"] for r in reps]
            g, _ = repair_many(T.ad, states, holes, temperature=0.0, max_batch=bs)
            greedy = [[s[q] for q in r["code"]] for s, r in zip(g, reps)]
            st = [s for s in states for _ in range(N_SAMPLES)]
            hl = [h for h in holes for _ in range(N_SAMPLES)]
            rngs = [rng_for("mia-sample", setting, r["pair_id"], s) for r in reps for s in range(N_SAMPLES)]
            sm, _ = repair_many(T.ad, st, hl, temperature=1.0, rngs=rngs, max_batch=bs)
            samples = [[s[q] for q in reps[k // N_SAMPLES]["code"]] for k, s in enumerate(sm)]
        for k, r in enumerate(reps):
            res.setdefault(r["pair_id"], {})[setting] = dict(
                greedy=greedy[k], samples=samples[k * N_SAMPLES:(k + 1) * N_SAMPLES])
    return res


def block_index(name):
    m = re.search(r"\.(?:layers|blocks|h)\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def gradnorms(T, recs):
    """Per-record gradient norms (record loss: total + per block; code loss: total)."""
    model = T.model
    # LLaDA caches rotary tables (and attention biases) in a shared dict; entries made under
    # inference_mode cannot enter autograd, so replace them with ordinary copies.
    for m in model.modules():
        for attr, v in vars(m).items():
            if attr.endswith("__cache") and isinstance(v, dict):
                for k in list(v):
                    if isinstance(v[k], torch.Tensor) and v[k].is_inference():
                        v[k] = v[k].clone()
    params = [(n, p) for n, p in model.named_parameters()]
    for _, p in params:
        p.requires_grad_(True)
    blocks = sorted({block_index(n) for n, _ in params})
    res = []
    for i, r in enumerate(recs):
        ids = r["ids"]
        n = len(ids) - 1
        y = torch.tensor([ids], device=T.device)
        if T.ar:
            def rec_loss():
                lg = T.logits(y).float()
                return F.cross_entropy(lg[0, 1:], y[0, 1:])

            def code_loss():
                lg = T.logits(y).float()
                c = torch.tensor(r["code"], device=T.device)
                return F.cross_entropy(lg[0, c], y[0, c])
        else:
            masks = diffusion_masks(r["pair_id"], n)

            def rec_loss():
                xs, ws = [], []
                for m in GRAD_MASKS:
                    t, pos = masks[m]
                    x = list(ids)
                    for q in pos:
                        x[q] = T.mask_id
                    xs.append(x)
                    w = torch.zeros(len(ids))
                    w[pos] = 1.0 / (t * n)
                    ws.append(w)
                lg = T.logits(torch.tensor(xs, device=T.device)).float()
                ce = F.cross_entropy(lg.transpose(1, 2), y.expand(len(xs), -1), reduction="none")
                return (ce * torch.stack(ws).to(T.device)).sum() / len(xs)

            def code_loss():
                x = list(ids)
                for q in r["code"]:
                    x[q] = T.mask_id
                lg = T.logits(torch.tensor([x], device=T.device)).float()
                c = torch.tensor(r["code"], device=T.device)
                return F.cross_entropy(lg[0, c], y[0, c])
        row = {}
        for kind, fn in (("record", rec_loss), ("code", code_loss)):
            model.zero_grad(set_to_none=True)
            loss = fn()
            loss.backward()
            have = [(name, p.grad) for name, p in params if p.grad is not None]
            # fp32 norm per tensor on the GPU (one temporary at a time), one host sync per record
            norms = torch.stack([g.float().norm() for _, g in have]).cpu().numpy().astype(np.float64)
            sq = {}
            for (name, _), v in zip(have, norms):
                b = block_index(name)
                sq[b] = sq.get(b, 0.0) + float(v) ** 2
            row[f"gradnorm_{kind}"] = float(np.sqrt(sum(sq.values())))
            row[f"loss_{kind}"] = float(loss.detach())
            if kind == "record":
                row["gradnorm_blocks"] = [float(np.sqrt(sq.get(b, 0.0))) for b in blocks]
        res.append(row)
        if i % 256 == 0:
            print(f"gradnorm {i}/{len(recs)}", flush=True)
    model.zero_grad(set_to_none=True)
    for _, p in params:
        p.requires_grad_(False)
    return res


@torch.no_grad()
def hidden(T, recs, bs):
    """Per-layer block outputs, mean over code tokens and over content tokens. float16 arrays."""
    blks = list(blocks_of(T.model))
    if not blks:  # fall back to any ModuleList of decoder layers
        raise RuntimeError("no decoder blocks found")
    store = {}

    def hook(k):
        def f(_, __, out):
            store[k] = out[0] if isinstance(out, tuple) else out
        return f
    hs = [b.register_forward_hook(hook(k)) for k, b in enumerate(blks)]
    code_pool = np.zeros((len(recs), len(blks), 0), np.float16)
    first = True
    try:
        for idx in batches(recs, lambda r: len(r["ids"]), bs):
            x = torch.tensor([recs[i]["ids"] for i in idx], device=T.device)
            T.logits(x)
            if first:
                d = store[0].shape[-1]
                code_pool = np.zeros((len(recs), len(blks), d), np.float16)
                all_pool = np.zeros((len(recs), len(blks), d), np.float16)
                first = False
            L = x.shape[1]
            for k in range(len(blks)):
                h = store[k].float()
                for b, i in enumerate(idx):
                    code_pool[i, k] = h[b, recs[i]["code"]].mean(0).cpu().numpy()
                    all_pool[i, k] = h[b, 1:L - 1].mean(0).cpu().numpy()
    finally:
        for h in hs:
            h.remove()
    return code_pool, all_pool


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["llada", "dream", *AR_MODELS], required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--design", default="main")
    ap.add_argument("--parts", default="gray,gen,grad,hidden")
    ap.add_argument("--max-pairs", type=int, default=0, help="debug")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/mia")
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0)
    T = Target(args.model, args.checkpoint)
    design = json.loads((MANIFEST / f"design_{args.design}.json").read_text())
    recs = load_records(T, design)
    if args.max_pairs:
        keep = sorted({r["pair_id"] for r in recs})[:args.max_pairs]
        recs = [r for r in recs if r["pair_id"] in keep]
    # fixed non-member prefix for ReCaLL: the first held-out natural passages, truncated
    held = set(design["natural_eval"]["heldout"][:8])
    prefix = []
    for line in open(MANIFEST / "natural.jsonl"):
        r = json.loads(line)
        if r["natural_id"] in held:
            prefix += T.tok(r["text"], add_special_tokens=False).input_ids
        if len(prefix) >= PREFIX_TOKENS:
            break
    prefix = prefix[:PREFIX_TOKENS]
    out_dir = args.out_dir / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = set(args.parts.split(","))
    timings = {}
    feats = [dict() for _ in recs]
    if "gray" in parts:
        t = time.time()
        g = graybox(T, recs, prefix, args.batch)
        cl = [[g[i]["tok_lp"][q - 1] for q in r["code"]] for i, r in enumerate(recs)] if T.ar \
            else code_lp_diffusion(T, recs, args.batch)
        for f, gi, c in zip(feats, g, cl):
            f.update(gi, code_lp=c)
        timings["gray"] = time.time() - t
    if "gen" in parts:
        t = time.time()
        gen = generation(T, recs, args.batch * 4)
        for f, r in zip(feats, recs):
            f["gen"] = gen[r["pair_id"]]
        timings["gen"] = time.time() - t
    if "grad" in parts:
        t = time.time()
        for f, gr in zip(feats, gradnorms(T, recs)):
            f.update(gr)
        timings["grad"] = time.time() - t
    if "hidden" in parts:
        t = time.time()
        cp, apool = hidden(T, recs, args.batch)
        np.savez(out_dir / f"{args.label}_hidden.npz", code=cp, all=apool,
                 record_id=np.array([r["record_id"] for r in recs]))
        timings["hidden"] = time.time() - t
    with open(out_dir / f"{args.label}_features.jsonl", "w") as fh:
        for r, f in zip(recs, feats):
            row = {k: r[k] for k in ("pair_id", "record_id", "member", "exposure", "split", "code_text", "code")}
            row.update(n_tokens=len(r["ids"]) - 1, zlib_bytes=len(zlib.compress(r["text"].encode())),
                       code_ids=[r["ids"][q] for q in r["code"]], **f)
            fh.write(json.dumps(row) + "\n")
    meta = dict(model=args.model, label=args.label, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                revision=T.revision, family="autoregressive" if T.ar else "diffusion", n_records=len(recs),
                parts=sorted(parts), n_masks=N_MASKS, grad_masks=GRAD_MASKS, n_samples=N_SAMPLES,
                recall_prefix_tokens=len(prefix), script_sha256=sha(__file__), timings=timings,
                seconds=time.time() - t0)
    (out_dir / f"{args.label}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
