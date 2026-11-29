"""Cycling chains and reset repairs that share one fixed mask schedule (Experiments 3-5).

For a start x0 and a schedule of masks m_1..m_C:
  chain:  x_k = repair(x_{k-1}, m_k)     (continuous cycling)
  reset:  r_k = repair(x0, m_k)          (independent repair of the original start)
Both arms repair exactly the same holes, so their forward-evaluation budgets match.

Greedy repair is a deterministic function of (state, holes), so with a RepairCache identical
(state, holes) requests are computed once. Code-only geometries revisit the same few states
and masks constantly, which makes them cheap. Reported nfe is always the nominal count (one call per
repaired token); RepairCache.computed counts calls actually run. In bf16 the cached value is whatever
the first batch computed (see sampler.py on batch dependence); runs replay with identical job sets.
"""
from .sampler import repair_many, rng_for


class RepairCache:
    def __init__(self):
        self.memo = {}
        self.nominal = 0
        self.computed = 0

    def stats(self):
        return dict(cache_entries=len(self.memo), nominal_nfe=self.nominal, computed_nfe=self.computed)


def repair_cached(adapter, states, hole_lists, cache, max_batch=128):
    keys = [(tuple(s), tuple(h)) for s, h in zip(states, hole_lists)]
    todo = list(dict.fromkeys(k for k in keys if k[1] and k not in cache.memo))
    if todo:
        out, nfe = repair_many(adapter, [list(k[0]) for k in todo], [list(k[1]) for k in todo],
                               temperature=0.0, max_batch=max_batch)
        for k, o, n in zip(todo, out, nfe):
            cache.memo[k] = (tuple(o), n)
        cache.computed += sum(nfe)
    res, nfes = [], []
    for k in keys:
        o, n = cache.memo[k] if k[1] else (k[0], 0)
        res.append(list(o))
        nfes.append(n)
    cache.nominal += sum(nfes)
    return res, nfes


def repair(adapter, states, hole_lists, temperature=0.0, rngs=None, cache=None, max_batch=128):
    if temperature == 0 and cache is not None:
        return repair_cached(adapter, states, hole_lists, cache, max_batch)
    return repair_many(adapter, states, hole_lists, temperature=temperature, rngs=rngs, max_batch=max_batch)


def chains_and_resets(adapter, starts, schedules, temperature=0.0, draw_keys=None, cache=None,
                      max_batch=128, arms=("chain", "reset")):
    """starts: list of canvases; schedules: per start a list of C hole lists.

    Returns {arm: dict(states=[n][C] canvases, nfe=[n][C])}. Temperature-1 draws are seeded by
    draw_keys[i] (chain: one stream per chain; reset: one stream per (start, cycle)).
    """
    n = len(starts)
    C = len(schedules[0]) if n else 0
    assert all(len(s) == C for s in schedules)
    stoch = temperature != 0
    out = {}
    if "chain" in arms:
        rngs = [rng_for("paired-chain-draw", *draw_keys[i]) for i in range(n)] if stoch else None
        states = [list(s) for s in starts]
        rec = dict(states=[[] for _ in range(n)], nfe=[[] for _ in range(n)])
        for c in range(C):
            states, nfe = repair(adapter, states, [s[c] for s in schedules], temperature, rngs, cache, max_batch)
            for i in range(n):
                rec["states"][i].append(states[i])
                rec["nfe"][i].append(nfe[i])
        out["chain"] = rec
    if "reset" in arms:
        flat = [(i, c) for i in range(n) for c in range(C)]
        rngs = [rng_for("paired-reset-draw", *draw_keys[i], c) for i, c in flat] if stoch else None
        y, nfe = repair(adapter, [starts[i] for i, _ in flat], [schedules[i][c] for i, c in flat],
                        temperature, rngs, cache, max_batch)
        rec = dict(states=[[None] * C for _ in range(n)], nfe=[[0] * C for _ in range(n)])
        for (i, c), yi, k in zip(flat, y, nfe):
            rec["states"][i][c] = yi
            rec["nfe"][i][c] = k
        out["reset"] = rec
    return out
