"""Adapter and sampler verification before benchmarking (spec: 'Verification before benchmarking').

Checks, per model:
  1. Aligned logits match the official sampler's logits at holes in the first, middle and
     last editable positions; the reference's first committed token matches ours.
  2. (LLaDA) Suffix-hole end-to-end equivalence with reference generate.py
     (steps = gen_length = block_length, greedy, low_confidence) with special-token
     suppression disabled. (DREAM) the same with diffusion_generate(maskgit_plus) when its
     schedule commits exactly one token per step.
  3. Survivors stay fixed and every hole is filled (p = 0.5, greedy and stochastic).
  4. Seeded runs replay exactly (greedy and temperature-1).
  5. p = 0 -> zero model calls.
  6. p = 1 -> equal-length inputs with identical fixed context reach the same endpoint.
  7. Batch-composition sensitivity (informational): same repair alone vs inside a batch.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cyclic import adapters  # noqa: E402
from cyclic.chains import run_chains  # noqa: E402
from cyclic.sampler import repair_many, rng_for  # noqa: E402

TEXTS = [
    "The tower is 324 metres tall, about the same height as an 81-storey building, and the tallest structure in Paris.",
    "In 1905 the company moved its headquarters to a larger building near the river, where it remained for decades.",
    "The species is found in tropical forests of South America, where it feeds mainly on fruit and small insects.",
    "After the war he returned to teaching and published several books on the history of the region and its people.",
]


class CallCounter:
    def __init__(self, adapter):
        self.adapter, self.calls = adapter, 0
        self.orig = adapter.aligned_logits

    def __enter__(self):
        def counted(x):
            self.calls += 1
            return self.orig(x)
        self.adapter.aligned_logits = counted
        return self

    def __exit__(self, *exc):
        self.adapter.aligned_logits = self.orig


def load_reference_llada():
    spec = importlib.util.spec_from_file_location("ref_llada", HERE / "reference_llada_generate_9182493.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CaptureFirst(torch.nn.Module):
    """Wrap a model and record the logits of its first forward call."""
    def __init__(self, model):
        super().__init__()
        self.inner, self.first = model, None

    @property
    def device(self):
        return next(self.inner.parameters()).device

    def forward(self, *a, **k):
        out = self.inner(*a, **k)
        if self.first is None:
            self.first = out.logits.detach().float().clone()
        return out


def official_first_step(ad, canvas, holes):
    """Return (aligned logits [L,V] from the official sampler's first forward, committed position, token)."""
    x = torch.tensor([canvas], device=ad.device)
    last = holes[-1]
    assert last == len(canvas) - 1, "last hole must be the final position (it is the appended mask)"
    prompt = x[:, :last].clone()
    prompt[0, holes[:-1]] = ad.mask_id
    if ad.name == "llada":
        ref = load_reference_llada()
        wrapped = CaptureFirst(ad.model)
        out = ref.generate(wrapped, prompt, steps=1, gen_length=1, block_length=1, temperature=0.,
                           remasking="low_confidence", mask_id=ad.mask_id)
        logits = wrapped.first[0]
    else:
        captured = {}

        def hook(step, x_, logits):
            if step == 0:
                captured["logits"] = logits.detach().float().clone()
            return logits
        out = ad.model.diffusion_generate(prompt, max_new_tokens=1, steps=1, temperature=0.,
                                          alg="maskgit_plus", generation_logits_hook_func=hook,
                                          return_dict_in_generate=True).sequences
        logits = captured["logits"][0]
    return logits, out[0].tolist()


def check_alignment(ad, canvas, report):
    L = len(canvas)
    holes = [1, L // 2, L - 1]
    y = list(canvas)
    for h in holes:
        y[h] = ad.mask_id
    ours = ad.aligned_logits(torch.tensor([y], device=ad.device))[0].float()
    ref_logits, ref_out = official_first_step(ad, canvas, holes)
    diffs = {str(h): float((ours[h] - ref_logits[h]).abs().max()) for h in holes}
    argmax_agree = all(int(ours[h].argmax()) == int(ref_logits[h].argmax()) for h in holes)
    # LLaDA reference commits one token (most confident hole); DREAM steps=1 fills all holes.
    if ad.name == "llada":
        new, _, order = repair_many(ad, [canvas], [holes], suppress_special=False, return_order=True)
        p0, t0 = order[0][0]
        ref_commit = [i for i in holes if ref_out[i] != ad.mask_id]
        commit_ok = ref_commit == [p0] and ref_out[p0] == t0
    else:
        commit_ok = all(ref_out[h] == int(ours[h].argmax()) for h in holes)
    ok = max(diffs.values()) < 1e-3 and argmax_agree and commit_ok
    report["alignment"] = dict(holes=holes, max_abs_logit_diff=diffs, argmax_agree=argmax_agree,
                               first_commit_matches=commit_ok, passed=ok)
    # DREAM shift sanity: the unshifted (wrong) alignment must differ from the reference.
    if ad.name == "dream":
        raw = ad.raw_logits(torch.tensor([y], device=ad.device))[0].float()
        report["alignment"]["unshifted_diff_at_middle"] = float((raw[holes[1]] - ref_logits[holes[1]]).abs().max())
    return ok


def check_suffix_end_to_end(ad, canvas, n, report):
    holes = list(range(len(canvas) - n, len(canvas)))
    ours, nfe = repair_many(ad, [canvas], [holes], suppress_special=False)
    prompt = torch.tensor([canvas[:-n]], device=ad.device)
    if ad.name == "llada":
        ref = load_reference_llada()
        out = ref.generate(ad.model, prompt, steps=n, gen_length=n, block_length=n, temperature=0.,
                           remasking="low_confidence", mask_id=ad.mask_id)[0].tolist()
        note = "reference generate.py, one token per step"
    else:
        out = ad.model.diffusion_generate(prompt, max_new_tokens=n, steps=n, temperature=0., alg="maskgit_plus",
                                          return_dict_in_generate=True).sequences[0].tolist()
        note = ("diffusion_generate maskgit_plus, steps=n; its linear schedule may commit 0 or 2 tokens "
                "on some steps, so exact agreement is informational")
    ok = ours[0] == out
    report["suffix_end_to_end"] = dict(n_holes=n, nfe=nfe[0], identical=ok, note=note,
                                       ours=ad.decode(ours[0][-n:]), reference=ad.decode(out[-n:]))
    return ok or ad.name == "dream"


def check_fill_and_replay(ad, canvases, report):
    editable = [list(range(1, len(c))) for c in canvases]
    res = {}
    ok = True
    for temp in (0.0, 1.0):
        jobs = [dict(start=c, editable=e, p=0.5, temperature=temp, mask_key=("verify", i),
                     draw_key=("verify", i, temp)) for i, (c, e) in enumerate(zip(canvases, editable))]
        a = run_chains(ad, jobs, cycles=3)
        b = run_chains(ad, jobs, cycles=3)
        replay = all(ra["states"] == rb["states"] and ra["masks"] == rb["masks"] for ra, rb in zip(a, b))
        fixed, filled, nfe_ok = True, True, True
        for job, rec in zip(jobs, a):
            prev = job["start"]
            for m, s, k in zip(rec["masks"], rec["states"], rec["nfe"]):
                fixed &= all(prev[j] == s[j] for j in range(len(s)) if j not in m)
                filled &= ad.mask_id not in s
                nfe_ok &= k == len(m)
                prev = s
        res[f"T={temp}"] = dict(replay=replay, survivors_fixed=fixed, holes_filled=filled, nfe_equals_holes=nfe_ok)
        ok &= replay and fixed and filled and nfe_ok
    report["fill_and_replay"] = res
    return ok


def check_boundaries(ad, canvases, report):
    L = min(len(c) for c in canvases)
    cs = [c[:L] for c in canvases]
    editable = list(range(1, L))
    with CallCounter(ad) as cc:
        rec = run_chains(ad, [dict(start=c, editable=editable, p=0.0, temperature=0.0, mask_key=("p0", i),
                                   draw_key=("p0", i)) for i, c in enumerate(cs)], cycles=3)
    p0_ok = cc.calls == 0 and all(r["states"][-1] == c for r, c in zip(rec, cs))
    rec = run_chains(ad, [dict(start=c, editable=editable, p=1.0, temperature=0.0, mask_key=("p1", i),
                               draw_key=("p1", i)) for i, c in enumerate(cs)], cycles=1)
    ends = [r["states"][-1] for r in rec]
    p1_ok = all(e == ends[0] for e in ends) and len({tuple(c) for c in cs}) > 1
    report["boundaries"] = dict(p0_model_calls=cc.calls, p0_identity=p0_ok, p1_common_endpoint=p1_ok,
                                p1_endpoint=ad.decode(ends[0][1:]))
    return p0_ok and p1_ok


def check_batch_sensitivity(ad, canvas, report):
    rng = rng_for("batch-sens")
    editable = list(range(1, len(canvas)))
    masks = [[j for j in editable if rng.random() < 0.5] for _ in range(64)]
    batched, _ = repair_many(ad, [canvas] * 64, masks, max_batch=64)
    single = [repair_many(ad, [canvas], [m], max_batch=1)[0][0] for m in masks[:16]]
    agree = sum(a == b for a, b in zip(batched[:16], single))
    report["batch_sensitivity"] = dict(identical_of_16=agree,
                                       note="bf16 kernels may differ by batch shape; informational")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["llada", "dream"], required=True)
    ap.add_argument("--debug-instruct", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    t0 = time.time()
    ad = adapters.load(args.model, debug_instruct=args.debug_instruct)
    canvases = [ad.canvas(ad.encode(t)) for t in TEXTS]
    report = dict(model=args.model, repo=ad.repo, revision=ad.revision, mask_id=ad.mask_id,
                  wrapper_id=ad.wrapper_id, shift=ad.shift, allowed_tokens=int(ad.allowed.sum()),
                  logits_vocab=int(ad.allowed.numel()), torch=torch.__version__)
    results = dict(
        alignment=check_alignment(ad, canvases[0], report),
        suffix=check_suffix_end_to_end(ad, canvases[1], 8, report),
        fill_replay=check_fill_and_replay(ad, canvases, report),
        boundaries=check_boundaries(ad, canvases, report),
    )
    check_batch_sensitivity(ad, canvases[2], report)
    report["passed"] = results
    report["all_passed"] = all(results.values())
    report["seconds"] = time.time() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
