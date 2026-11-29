"""Shared cyclic sampler: Bernoulli masking + one-token-per-call confidence repair.

All repairs are batched across independent chains of equal canvas length. Each
row's decisions depend only on its own state (and its own RNG for stochastic
draws), so batching changes wall time, not the algorithm. Numerical results in
bf16 can still depend on batch shape; replay uses identical batching.
"""
import hashlib

import numpy as np
import torch

NEG = float("-inf")


def rng_for(*key):
    """Deterministic numpy Generator from an arbitrary key tuple."""
    digest = hashlib.sha256("/".join(map(str, key)).encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "little")))


def bernoulli_mask(rng, editable, p):
    """Return sorted hole positions: each editable position erased independently with prob p."""
    editable = np.asarray(editable)
    return editable[rng.random(len(editable)) < p].tolist()


def _first_argmax(values):
    """Index of the maximum along the last dim, breaking ties by lowest index."""
    best = values.max(dim=-1, keepdim=True).values
    idx = torch.arange(values.shape[-1], device=values.device).expand_as(values)
    return torch.where(values == best, idx, values.shape[-1]).min(dim=-1).values


@torch.inference_mode()
def _repair_batch(adapter, x, holes, temperature, rngs, suppress_special=True):
    """Repair a batch of equal-length canvases in place.

    x: LongTensor [B, L] (completed or partially masked); holes: BoolTensor [B, L].
    Returns (x, nfe[B], order) where order[b] is the list of (position, token) commits.
    """
    B, L = x.shape
    x = x.clone()
    holes = holes.clone()
    x[holes] = adapter.mask_id
    nfe = torch.zeros(B, dtype=torch.long)
    order = [[] for _ in range(B)]
    allowed = adapter.allowed
    while True:
        active = holes.any(dim=1).nonzero().flatten()
        if active.numel() == 0:
            break
        logits = adapter.aligned_logits(x[active]).float()  # [b, L, V]
        if suppress_special:
            logits[..., ~allowed] = NEG
        logz = torch.logsumexp(logits, dim=-1)
        top_logit = logits.max(dim=-1).values
        confidence = (top_logit - logz).masked_fill(~holes[active], NEG)  # log top-token prob
        pos = _first_argmax(confidence)  # [b]
        rows = logits[torch.arange(len(active), device=x.device), pos]  # [b, V]
        if temperature == 0:
            tok = _first_argmax(rows)
        else:
            probs = torch.softmax(rows / temperature, dim=-1).double()
            cdf = probs.cumsum(dim=-1)
            u = torch.tensor([rngs[int(b)].random() for b in active], device=x.device, dtype=torch.double)
            u = u * cdf[:, -1]
            tok = torch.searchsorted(cdf, u.unsqueeze(1)).squeeze(1).clamp_max(rows.shape[-1] - 1)
            # never land on a zero-probability token because of rounding
            bad = probs.gather(1, tok.unsqueeze(1)).squeeze(1) == 0
            if bad.any():
                tok[bad] = rows[bad].argmax(-1)
        x[active, pos] = tok
        holes[active, pos] = False
        nfe[active.cpu()] += 1
        for b, p_, t_ in zip(active.tolist(), pos.tolist(), tok.tolist()):
            order[b].append((p_, t_))
    if (x == adapter.mask_id).any():
        raise RuntimeError("mask token left in a repaired canvas")
    return x, nfe, order


def repair_many(adapter, states, hole_lists, temperature=0.0, rngs=None, max_batch=128,
                suppress_special=True, return_order=False):
    """Repair many canvases. states: list of token-id lists; hole_lists: list of position lists.

    Rows are grouped by canvas length and processed in chunks of ``max_batch``.
    Returns (repaired states, nfe list[, commit orders]).
    """
    n = len(states)
    out, nfe, orders = [None] * n, [0] * n, [None] * n
    if rngs is None:
        rngs = [None] * n
    groups = {}
    for i, s in enumerate(states):
        if hole_lists[i]:
            groups.setdefault(len(s), []).append(i)
        else:  # empty mask: identity transition, zero model calls
            out[i], orders[i] = list(s), []
    device = adapter.device
    for length, idx in sorted(groups.items()):
        # longest repairs first so chunks finish together
        idx = sorted(idx, key=lambda i: -len(hole_lists[i]))
        for c in range(0, len(idx), max_batch):
            chunk = idx[c:c + max_batch]
            x = torch.tensor([states[i] for i in chunk], device=device)
            h = torch.zeros_like(x, dtype=torch.bool)
            for r, i in enumerate(chunk):
                h[r, hole_lists[i]] = True
            y, k, order = _repair_batch(adapter, x, h, temperature, [rngs[i] for i in chunk],
                                        suppress_special)
            y = y.tolist()
            for r, i in enumerate(chunk):
                out[i], nfe[i], orders[i] = y[r], int(k[r]), order[r]
    for i in range(n):
        survivors_changed = any(a != b for j, (a, b) in enumerate(zip(states[i], out[i]))
                                if j not in set(hole_lists[i]))
        if survivors_changed:
            raise RuntimeError("repair changed a surviving token")
    return (out, nfe, orders) if return_order else (out, nfe)
