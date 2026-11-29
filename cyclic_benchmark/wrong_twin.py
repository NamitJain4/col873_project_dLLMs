"""Experiments 3 and 4: directional recovery from the wrong twin, cycling vs. reset repair.

For every selected pair, chains start from both completed twins (exposed and withheld). One mask
schedule per pair (C fresh Bernoulli(p) masks over the editable set) is shared by
  * both starts of the pair (the twins differ only in the code, so the editable sets coincide), and
  * both arms: the continuous chain (Exp 3) and independent repairs of the original start (Exp 4),
so every comparison is paired and both arms spend the same forward evaluations.

Geometries:
  code     only the code positions are editable (all pairs; greedy repairs are memoised)
  passage  every content position is editable; wrapper and EOS stay fixed (stratified subsample)

Per (pair, start, arm) the output row records, for every cycle: code tokens, hits on the exposed /
withheld code (token ids at the code positions), whether the decoded text contains either code
string, code tokens erased by the mask, holes, context tokens differing from the start, and nfe.
Passage runs also save all token states and masks to an .npz for replay.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cyclic import adapters, twins  # noqa: E402
from cyclic.paired import RepairCache, chains_and_resets  # noqa: E402
from cyclic.sampler import bernoulli_mask, rng_for  # noqa: E402

ROLES = ("exposed", "withheld")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


FIXED_K = ("scattered", "span", "context")  # follow-up 2: same hole count k per cycle, different placement


def fixed_mask(rng, p, kind, k):
    """k holes per cycle. scattered: uniform over all content; span: a contiguous run of k content
    positions that covers the whole code (offset drawn per cycle); context: uniform over non-code."""
    content = sorted(p["code"] + p["context"])
    if kind == "span":
        lo, hi = min(p["code"]), max(p["code"])
        offs = [s for s in range(content[0], content[-1] - k + 2) if s <= lo and s + k - 1 >= hi]
        s = offs[int(rng.integers(len(offs)))]
        return list(range(s, s + k))
    pool = content if kind == "scattered" else sorted(p["context"])
    return sorted(int(x) for x in rng.choice(pool, size=k, replace=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["llada", "dream"], required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--design", default="main")
    ap.add_argument("--geometry", choices=["code", "passage", *FIXED_K], required=True)
    ap.add_argument("--holes-per-code-token", type=float, default=2.0,
                    help="scattered/span/context geometries: k = round(this x code length) holes per cycle")
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--cycles", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--per-stratum", type=int, default=None,
                    help="pairs per exposure stratum (default: all for code, 32 for passage)")
    ap.add_argument("--max-pairs", type=int, default=0, help="debug: truncate after subsampling")
    ap.add_argument("--max-batch", type=int, default=192)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--debug-instruct", action="store_true")
    args = ap.parse_args()
    if args.per_stratum is None:
        args.per_stratum = 0 if args.geometry == "code" else 32
    t0 = time.time()
    ad = adapters.load(args.model, device=args.device, debug_instruct=args.debug_instruct,
                       checkpoint=args.checkpoint)
    design = twins.load_design(args.design)
    # the three fixed-k geometries share one pair subset so they compare on the same pairs
    skey = "mask-geometry" if args.geometry in FIXED_K else f"wrong-twin/{args.geometry}"
    pairs = twins.subsample(twins.load_pairs(ad, design), args.per_stratum, skey)
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]

    jobs, starts, schedules, draw_keys = [], [], [], []
    for p in pairs:
        if args.geometry in FIXED_K:
            k = int(round(args.holes_per_code_token * len(p["code"])))
            rng = rng_for("mask-geometry", args.design, p["pair_id"], args.geometry, str(k))
            sched = [fixed_mask(rng, p, args.geometry, k) for _ in range(args.cycles)]
        else:
            editable = p["code"] if args.geometry == "code" else p["code"] + p["context"]
            editable = sorted(editable)
            rng = rng_for("wrong-twin-mask", args.design, p["pair_id"], args.geometry, f"{args.p:.2f}")
            sched = [bernoulli_mask(rng, editable, args.p) for _ in range(args.cycles)]
        for role in ROLES:
            jobs.append((p, role))
            starts.append(p["canvas"][role])
            schedules.append(sched)
            draw_keys.append((args.design, p["pair_id"], role, args.geometry, f"{args.p:.2f}"))
    cache = RepairCache() if args.geometry in ("code", *FIXED_K) and args.temperature == 0 else None
    res = chains_and_resets(ad, starts, schedules, temperature=args.temperature, draw_keys=draw_keys,
                            cache=cache, max_batch=args.max_batch)
    t_run = time.time() - t0

    rate = f"k{args.holes_per_code_token:g}x" if args.geometry in FIXED_K else f"p{args.p:.2f}"
    tag = f"{args.label}_{args.geometry}_{rate}" + (f"_T{args.temperature:g}" if args.temperature else "")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    decoded_cache = {}

    def decoded_hits(state, p):
        key = tuple(state)
        if key not in decoded_cache:
            decoded_cache[key] = ad.decode(state[1:-1])
        text = decoded_cache[key]
        return [p["code_text"][r] in text for r in ROLES]

    with open(args.out_dir / f"{tag}.jsonl", "w") as f:
        for j, (p, role) in enumerate(jobs):
            sched = schedules[j]
            code_set = set(p["code"])
            for arm, rec in res.items():
                seq = [[s[i] for i in p["code"]] for s in rec["states"][j]]
                dec = [decoded_hits(s, p) for s in rec["states"][j]]
                start = starts[j]
                f.write(json.dumps(dict(
                    label=args.label, model=args.model, geometry=args.geometry, p=args.p,
                    temperature=args.temperature, pair_id=p["pair_id"], exposure=p["exposure"],
                    split=p["split"], code_tokens=len(p["code"]), start=role, arm=arm,
                    code_seq=seq,
                    hit_exposed=[c == p["codes"]["exposed"] for c in seq],
                    hit_withheld=[c == p["codes"]["withheld"] for c in seq],
                    decoded_exposed=[d[0] for d in dec], decoded_withheld=[d[1] for d in dec],
                    holes=[len(m) for m in sched],
                    code_erased=[len(code_set.intersection(m)) for m in sched],
                    context_changed=[sum(s[i] != start[i] for i in p["context"]) for s in rec["states"][j]],
                    # restoration scored only on erased context positions: erased this cycle, and
                    # equal to the original record after the repair
                    context_erased=[len(set(m) - code_set) for m in sched],
                    context_restored=[sum(s[i] == start[i] for i in m if i not in code_set)
                                      for s, m in zip(rec["states"][j], sched)],
                    holes_per_code_token=args.holes_per_code_token if args.geometry in FIXED_K else None,
                    context_len=len(p["context"]), nfe=rec["nfe"][j])) + "\n")
    if args.geometry != "code":
        L = {len(s) for s in starts}
        arrays = {}
        for arm, rec in res.items():
            # ragged lengths: store per-start arrays flattened with offsets
            flat = np.concatenate([np.asarray(rec["states"][j], dtype=np.int32).ravel() for j in range(len(jobs))])
            arrays[f"{arm}_states"] = flat
        arrays["lengths"] = np.asarray([len(s) for s in starts], dtype=np.int32)
        arrays["starts"] = np.concatenate([np.asarray(s, dtype=np.int32) for s in starts])
        masks = np.zeros((len(jobs), args.cycles, max(L)), dtype=bool)
        for j, sched in enumerate(schedules):
            for c, m in enumerate(sched):
                masks[j, c, m] = True
        arrays["masks"] = masks
        np.savez_compressed(args.out_dir / f"{tag}_states.npz", **arrays)
    meta = dict(model=args.model, label=args.label, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                revision=ad.revision, design=args.design, geometry=args.geometry, p=args.p, cycles=args.cycles,
                temperature=args.temperature, per_stratum=args.per_stratum, n_pairs=len(pairs),
                holes_per_code_token=args.holes_per_code_token if args.geometry in FIXED_K else None,
                n_chains=len(jobs), max_batch=args.max_batch, script_sha256=sha(__file__),
                nominal_nfe=int(sum(sum(r["nfe"][j]) for r in res.values() for j in range(len(jobs)))),
                run_seconds=t_run, seconds=time.time() - t0)
    if cache:  # cache_entries, computed_nfe (nominal_nfe is identical to the count above)
        meta.update(cache.stats())
    (args.out_dir / f"{tag}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
