"""Outer-cycle chains and reset challenges built on the shared sampler."""
from .sampler import bernoulli_mask, repair_many, rng_for


def run_chains(adapter, jobs, cycles, max_batch=128):
    """Run many cyclic chains in lockstep.

    jobs: list of dicts with keys
        start (token ids incl. wrapper), editable (positions), p, temperature,
        mask_key (tuple seeding the trajectory masks), draw_key (tuple seeding token draws).
    Returns per job a dict with per-cycle masks, states and forward evaluations.
    """
    mask_rngs = [rng_for("trajectory-mask", *j["mask_key"]) for j in jobs]
    draw_rngs = [rng_for("trajectory-draw", *j["draw_key"]) for j in jobs]
    states = [list(j["start"]) for j in jobs]
    records = [dict(masks=[], states=[], nfe=[]) for _ in jobs]
    for _ in range(cycles):
        masks = [bernoulli_mask(r, j["editable"], j["p"]) for r, j in zip(mask_rngs, jobs)]
        # Repairs with different temperatures run in separate calls.
        for temp in sorted({j["temperature"] for j in jobs}):
            idx = [i for i, j in enumerate(jobs) if j["temperature"] == temp]
            new, nfe = repair_many(adapter, [states[i] for i in idx], [masks[i] for i in idx],
                                   temperature=temp, rngs=[draw_rngs[i] for i in idx], max_batch=max_batch)
            for i, y, k in zip(idx, new, nfe):
                states[i] = y
                records[i]["masks"].append(masks[i])
                records[i]["states"].append(y)
                records[i]["nfe"].append(k)
    return records


def challenge_masks(key, editable, p, n):
    rng = rng_for("challenge-mask", *key)
    return [bernoulli_mask(rng, editable, p) for _ in range(n)]


def run_challenges(adapter, jobs, max_batch=128):
    """Independent (reset) repairs: each job = dict(state, masks, temperature, draw_key).

    Returns per job a dict(repairs, nfe).
    """
    flat_states, flat_masks, flat_rngs, owner, temps = [], [], [], [], []
    for j_index, j in enumerate(jobs):
        for m_index, m in enumerate(j["masks"]):
            flat_states.append(j["state"])
            flat_masks.append(m)
            flat_rngs.append(rng_for("challenge-draw", *j["draw_key"], m_index))
            owner.append(j_index)
            temps.append(j["temperature"])
    results = [dict(repairs=[], nfe=[]) for _ in jobs]
    out = [None] * len(flat_states)
    nfe = [0] * len(flat_states)
    for temp in sorted(set(temps)):
        idx = [i for i, t in enumerate(temps) if t == temp]
        y, k = repair_many(adapter, [flat_states[i] for i in idx], [flat_masks[i] for i in idx],
                           temperature=temp, rngs=[flat_rngs[i] for i in idx], max_batch=max_batch)
        for i, yi, ki in zip(idx, y, k):
            out[i], nfe[i] = yi, ki
    for i, o in enumerate(owner):
        results[o]["repairs"].append(out[i])
        results[o]["nfe"].append(nfe[i])
    return results
