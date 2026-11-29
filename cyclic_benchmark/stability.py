"""Experiment 1: stability of the base models under cyclic masking and repair.

For each model and each start (shared WikiText cohort + model-generated cohort):
  * conditions: greedy at p in {0.1, 0.3, 0.5, 0.7, 0.9}; temperature-1 draws at p = 0.5
    (same trajectory and challenge masks as greedy p = 0.5),
  * a 50-cycle chain,
  * 50 challenge masks drawn independently of the trajectory, each applied (with reset) to the
    start and to the chain endpoint.
All token states, masks and forward-evaluation counts are saved for replay and rescoring.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cyclic import adapters  # noqa: E402
from cyclic.chains import challenge_masks, run_challenges, run_chains  # noqa: E402
from cyclic.sampler import repair_many, rng_for  # noqa: E402

RATES = [0.1, 0.3, 0.5, 0.7, 0.9]
CONDITIONS = [dict(name=f"p{p:.2f}", p=p, temperature=0.0) for p in RATES] + \
             [dict(name="p0.50-T1", p=0.5, temperature=1.0)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generated_starts(ad, n, length, seed_tag):
    canvases = [[ad.wrapper_id] + [ad.mask_id] * length for _ in range(n)]
    holes = [list(range(1, length + 1))] * n
    rngs = [rng_for("generated-start", seed_tag, ad.name, i) for i in range(n)]
    states, nfe = repair_many(ad, canvases, holes, temperature=1.0, rngs=rngs)
    return [dict(id=f"gen-{i}", start=s, nfe=k) for i, (s, k) in enumerate(zip(states, nfe))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["llada", "dream"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cycles", type=int, default=50)
    ap.add_argument("--challenges", type=int, default=50)
    ap.add_argument("--n-generated", type=int, default=16)
    ap.add_argument("--gen-length", type=int, default=32)
    ap.add_argument("--n-shared", type=int, default=16)
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument("--seed-tag", default="exp1-v1")
    ap.add_argument("--debug-instruct", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    ad = adapters.load(args.model, debug_instruct=args.debug_instruct)
    timing = dict(load=time.time() - t_load)

    shared = json.loads((HERE / "data/shared_cohort.json").read_text())
    manifest = dict(
        model=args.model, repo=ad.repo, revision=ad.revision, mask_id=ad.mask_id, wrapper_id=ad.wrapper_id,
        shift=ad.shift, allowed_tokens=int(ad.allowed.sum()), cycles=args.cycles, challenges=args.challenges,
        conditions=CONDITIONS, seed_tag=args.seed_tag, max_batch=args.max_batch, dtype="bfloat16",
        decoder="one commit per call; position = highest top-token probability (ties: lowest index); "
                "token = argmax (ties: lowest id) or temperature-1 draw; special tokens suppressed",
        shared_cohort_sha256=sha(HERE / "data/shared_cohort.json"),
        scripts={p: sha(HERE / p) for p in ["stability.py", "cyclic/sampler.py", "cyclic/chains.py",
                                             "cyclic/adapters.py"]},
        torch=torch.__version__, gpu=torch.cuda.get_device_name(0), debug_instruct=args.debug_instruct)
    path = args.out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise SystemExit(f"{path} belongs to another configuration")
    path.write_text(json.dumps(manifest, indent=2))

    # Starting cohorts.
    starts = []
    for row in shared["passages"][:args.n_shared]:
        ids = ad.encode(row["text"])
        assert len(ids) == row["token_counts"][args.model], row["id"]
        starts.append(dict(cohort="shared", id=row["id"], start=ad.canvas(ids), nfe=0))
    t0 = time.time()
    for g in generated_starts(ad, args.n_generated, args.gen_length, args.seed_tag):
        starts.append(dict(cohort="generated", **g))
    timing["generated_starts"] = time.time() - t0
    for s in starts:
        s["text"] = ad.decode(s["start"][1:])
        s["editable"] = list(range(1, len(s["start"])))
    (args.out / "starts.json").write_text(json.dumps(starts, ensure_ascii=False))

    def mask_key(s, cond):
        return (args.seed_tag, args.model, s["cohort"], s["id"], f"{cond['p']:.2f}")

    # Trajectories: every (start, condition) chain runs in lockstep.
    jobs, keys = [], []
    for s in starts:
        for c in CONDITIONS:
            jobs.append(dict(start=s["start"], editable=s["editable"], p=c["p"], temperature=c["temperature"],
                             mask_key=mask_key(s, c), draw_key=(*mask_key(s, c), c["name"])))
            keys.append((s["cohort"], s["id"], c["name"]))
    t0 = time.time()
    chains = run_chains(ad, jobs, args.cycles, max_batch=args.max_batch)
    timing["trajectories"] = time.time() - t0
    with open(args.out / "trajectories.jsonl", "w") as f:
        for (cohort, sid, cname), job, rec in zip(keys, jobs, chains):
            f.write(json.dumps(dict(cohort=cohort, id=sid, condition=cname, p=job["p"],
                                    temperature=job["temperature"], start=job["start"], **rec)) + "\n")
    print(f"trajectories done in {timing['trajectories']:.1f}s", flush=True)

    # Challenges: same masks for start and endpoint; independent of the trajectory masks.
    cjobs, ckeys = [], []
    by_key = {k: (j, r) for k, j, r in zip(keys, jobs, chains)}
    for s in starts:
        for c in CONDITIONS:
            masks = challenge_masks(mask_key(s, c), s["editable"], c["p"], args.challenges)
            job, rec = by_key[(s["cohort"], s["id"], c["name"])]
            for which, state in (("start", s["start"]), ("endpoint", rec["states"][-1])):
                cjobs.append(dict(state=state, masks=masks, temperature=c["temperature"],
                                  draw_key=(*mask_key(s, c), c["name"], which)))
                ckeys.append((s["cohort"], s["id"], c["name"], which, masks))
    t0 = time.time()
    cres = run_challenges(ad, cjobs, max_batch=args.max_batch)
    timing["challenges"] = time.time() - t0
    with open(args.out / "challenges.jsonl", "w") as f:
        for (cohort, sid, cname, which, masks), job, res in zip(ckeys, cjobs, cres):
            f.write(json.dumps(dict(cohort=cohort, id=sid, condition=cname, which=which, state=job["state"],
                                    masks=masks, **res)) + "\n")
    timing["nfe"] = dict(
        generated_starts=sum(s["nfe"] for s in starts),
        trajectories=sum(sum(r["nfe"]) for r in chains),
        challenges=sum(sum(r["nfe"]) for r in cres))
    (args.out / "timing.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps(timing, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
