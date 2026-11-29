"""Twin-pair records (manifest_v1) shared by Experiments 3-5."""
import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent.parent / "data/manifest_v1"


def load_design(name="main"):
    return json.loads((MANIFEST / f"design_{name}.json").read_text())


def load_pairs(ad, design):
    """One dict per pair with both canvases ([wrapper] + content + [EOS]) keyed by role.

    The twins differ only at the code positions (asserted), so masks over any editable set can be
    shared between the two starts of a pair.
    """
    pairs = [json.loads(line) for line in open(MANIFEST / "twins.jsonl")][:design["pairs"]]
    eos = ad.tokenizer.eos_token_id
    out = []
    for p in pairs:
        pid = p["pair_id"]
        a = design["assignment"][pid]
        tok = p["tokens"][ad.name]
        code = [1 + i for i in tok["code_positions"]]
        canv = [ad.canvas(ad.encode(v["text"])) + [eos] for v in p["variants"]]
        assert len(canv[0]) == len(canv[1]) == tok["content_tokens"] + 2, pid
        assert all(canv[0][i] == canv[1][i] for i in range(len(canv[0])) if i not in code), pid
        e = a["exposed_variant"]
        roles = {"exposed": e, "withheld": 1 - e}
        out.append(dict(
            pair_id=pid, exposure=a["exposure"], split=design["detector_split"][pid], template=p["template"],
            code=code, context=[i for i in range(1, len(canv[0]) - 1) if i not in code],
            canvas={r: canv[v] for r, v in roles.items()},
            codes={r: [canv[v][i] for i in code] for r, v in roles.items()},
            code_text={r: p["variants"][v]["code"] for r, v in roles.items()}))
    return out


def subsample(pairs, per_stratum, key):
    """Deterministic stratified subsample: per_stratum pairs per exposure count (0 = all pairs)."""
    if not per_stratum:
        return pairs
    rank = lambda p: hashlib.sha256(f"{key}/{p['pair_id']}".encode()).hexdigest()  # noqa: E731
    keep = set()
    for e in sorted({p["exposure"] for p in pairs}):
        keep.update(p["pair_id"] for p in sorted((p for p in pairs if p["exposure"] == e), key=rank)[:per_stratum])
    return [p for p in pairs if p["pair_id"] in keep]
