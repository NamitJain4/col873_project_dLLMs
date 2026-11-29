"""Experiment 5: blinded membership audit on the controlled twin records.

Both twins share every context token, so the audit sees one canvas per pair with the code erased.
  1. Start: for each seed, the code is filled once by a temperature-1 repair of the blank canvas.
     The model never sees either candidate code.
  2. Trajectories: from each start, a greedy cycling chain and greedy independent repairs of the
     start (reset arm), both using the same per-(pair, seed, rate) mask schedule, so they cost the
     same forward evaluations. Geometry "code" makes only the code editable; "passage" makes every
     content token editable.
  3. The same trajectories are scored against both candidates (the exposed and the withheld code);
     scoring is done by analyse_audit.py.
Baselines computed here: the single-pass masked-token log p of each candidate (code erased, intact
context), the greedy one-shot infill, and the temperature-1 one-shot infills (= the starts).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cyclic import adapters, twins  # noqa: E402
from cyclic.paired import RepairCache, chains_and_resets  # noqa: E402
from cyclic.sampler import bernoulli_mask, repair_many, rng_for  # noqa: E402
from infill import code_logprobs  # noqa: E402

ROLES = ("exposed", "withheld")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["llada", "dream"], required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--design", default="main")
    ap.add_argument("--geometry", choices=["code", "passage"], default="code")
    ap.add_argument("--rates", default="0.3,0.5,0.9")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--cycles", type=int, default=50)
    ap.add_argument("--per-stratum", type=int, default=0, help="pairs per exposure stratum (0 = all)")
    ap.add_argument("--max-pairs", type=int, default=0, help="debug: truncate after subsampling")
    ap.add_argument("--max-batch", type=int, default=192)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--debug-instruct", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    ad = adapters.load(args.model, device=args.device, debug_instruct=args.debug_instruct,
                       checkpoint=args.checkpoint)
    design = twins.load_design(args.design)
    pairs = twins.subsample(twins.load_pairs(ad, design), args.per_stratum, f"audit/{args.geometry}")
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    rates = [float(r) for r in args.rates.split(",")]
    blank = {}
    for p in pairs:
        b = list(p["canvas"]["exposed"])
        for i in p["code"]:
            b[i] = ad.mask_id
        blank[p["pair_id"]] = b

    # baselines: single-pass candidate log-probs and greedy one-shot infill
    lp = code_logprobs(ad, [p["canvas"][r] for p in pairs for r in ROLES], [p["code"] for p in pairs for _ in ROLES],
                       [p["code"] for p in pairs for _ in ROLES], max_batch=args.max_batch)
    greedy, _ = repair_many(ad, [blank[p["pair_id"]] for p in pairs], [p["code"] for p in pairs],
                            temperature=0.0, max_batch=args.max_batch)
    # starts: one temperature-1 completion of the erased code per (pair, seed)
    keys = [(p, s) for p in pairs for s in range(args.seeds)]
    starts, start_nfe = repair_many(ad, [blank[p["pair_id"]] for p, _ in keys], [p["code"] for p, _ in keys],
                                    temperature=1.0, max_batch=args.max_batch,
                                    rngs=[rng_for("audit-start", args.design, p["pair_id"], s) for p, s in keys])
    t_base = time.time() - t0

    tag = f"{args.label}_{args.geometry}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / f"{tag}_pairs.jsonl", "w") as f:
        for k, p in enumerate(pairs):
            f.write(json.dumps(dict(
                label=args.label, model=args.model, pair_id=p["pair_id"], exposure=p["exposure"], split=p["split"],
                code_tokens=len(p["code"]), codes=p["codes"],
                logp_exposed=lp[2 * k], logp_withheld=lp[2 * k + 1],
                greedy_code=[greedy[k][i] for i in p["code"]],
                start_codes=[[starts[k * args.seeds + s][i] for i in p["code"]] for s in range(args.seeds)])) + "\n")

    cache = RepairCache() if args.geometry == "code" else None
    timing = {}
    with open(args.out_dir / f"{tag}_chains.jsonl", "w") as f:
        for rate in rates:
            t1 = time.time()
            schedules = []
            for p, s in keys:
                editable = sorted(p["code"] if args.geometry == "code" else p["code"] + p["context"])
                rng = rng_for("audit-mask", args.design, p["pair_id"], s, args.geometry, f"{rate:.2f}")
                schedules.append([bernoulli_mask(rng, editable, rate) for _ in range(args.cycles)])
            res = chains_and_resets(ad, starts, schedules, cache=cache, max_batch=args.max_batch)
            for j, (p, s) in enumerate(keys):
                code_set = set(p["code"])
                for arm, rec in res.items():
                    f.write(json.dumps(dict(
                        label=args.label, model=args.model, geometry=args.geometry, rate=rate, arm=arm,
                        pair_id=p["pair_id"], seed=s,
                        code_seq=[[st[i] for i in p["code"]] for st in rec["states"][j]],
                        code_erased=[len(code_set.intersection(m)) for m in schedules[j]],
                        holes=[len(m) for m in schedules[j]],
                        context_changed=[sum(st[i] != starts[j][i] for i in p["context"]) for st in rec["states"][j]],
                        nfe=rec["nfe"][j])) + "\n")
            timing[f"{rate:.2f}"] = time.time() - t1
            print(f"rate {rate}: {timing[f'{rate:.2f}']:.0f}s {cache.stats() if cache else ''}", flush=True)
    meta = dict(model=args.model, label=args.label, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                revision=ad.revision, design=args.design, geometry=args.geometry, rates=rates, seeds=args.seeds,
                cycles=args.cycles, per_stratum=args.per_stratum, n_pairs=len(pairs), max_batch=args.max_batch,
                start_nfe=int(sum(start_nfe)), script_sha256=sha(__file__), baseline_seconds=t_base,
                rate_seconds=timing, **(cache.stats() if cache else {}), seconds=time.time() - t0)
    (args.out_dir / f"{tag}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
