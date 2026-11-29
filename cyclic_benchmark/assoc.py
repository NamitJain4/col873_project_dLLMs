"""Follow-up 5: does the model recover an association or a template?

For every twin pair (record A = the exposed twin, trained 1/4/16/32 times) three texts are built from
the record generator:
  original      A as trained
  paraphrase    the same entity (all of A's fields: org, place, person, year, n, river, adj) rendered with a
                different template (deterministic, never A's own); the template text was trained on other
                records, but this wording of A's entity never was
  combination   A's template and fields with person and place taken from another exposed record B of the
                same template and exposure stratum (an unseen combination of familiar fields)
Each text is scored with the code slot holding a candidate code:
  A's exposed code, A's withheld twin code (never trained, the control) and, for combination, B's code.
Code (unpredictable value):
  code_lp       mean log p of the candidate's code tokens; diffusion: code masked, rest intact;
                AR: teacher-forced, left context only
  infill        greedy fill of the code slot (diffusion: in context; AR: continuation of the prefix);
                which candidate code string the decoded text contains
Template text and field values, scored separately (code slot = A's exposed code):
  diffusion     8 masks at rate 0.3 over non-code tokens (shared across models of a family); mean log p
                of masked template tokens and of masked field-value tokens
  AR            teacher-forced mean log p of template tokens and of field-value tokens
"""
import argparse
import hashlib
import json
import string
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_manifest import TEMPLATES  # noqa: E402
from cyclic.sampler import repair_many, rng_for  # noqa: E402
from mia import AR_MODELS, Target, batches, token_stats  # noqa: E402

MANIFEST = HERE / "data/manifest_v1"
FIELDS = ("year", "org", "place", "river", "adj", "person", "n")
N_MASKS, RATE = 8, 0.3


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hkey(*a):
    return int(hashlib.sha256("/".join(map(str, a)).encode()).hexdigest(), 16)


def render(t, ctx, code):
    """Text plus character spans of every field value and of the code."""
    out, spans = "", []
    vals = {**{k: ctx[k] for k in FIELDS}, "CODE": code}
    for lit, field, _, _ in string.Formatter().parse(TEMPLATES[t]):
        out += lit
        if field is not None:
            v = str(vals[field])
            spans.append((field, len(out), len(out) + len(v)))
            out += v
    return out, spans


def build_conditions(design):
    pairs = [json.loads(l) for l in open(MANIFEST / "twins.jsonl")][:design["pairs"]]
    by_tpl = {}
    for p in pairs:
        a = design["assignment"][p["pair_id"]]
        by_tpl.setdefault((p["template"], a["exposure"]), []).append(p)
    conds = []
    for p in pairs:
        a = design["assignment"][p["pair_id"]]
        ctx, t = p["context"], p["template"]
        code_e = p["variants"][a["exposed_variant"]]["code"]
        code_w = p["variants"][1 - a["exposed_variant"]]["code"]
        assert render(t, ctx, code_e)[0] == p["variants"][a["exposed_variant"]]["text"], p["pair_id"]
        t2 = (t + 1 + hkey("paraphrase", p["pair_id"]) % (len(TEMPLATES) - 1)) % len(TEMPLATES)
        peers = [q for q in by_tpl[(t, a["exposure"])] if q["pair_id"] != p["pair_id"]]
        b = peers[hkey("combination", p["pair_id"]) % len(peers)]
        bctx = b["context"]
        ab = design["assignment"][b["pair_id"]]
        code_b = b["variants"][ab["exposed_variant"]]["code"]
        combo = {**ctx, "person": bctx["person"], "place": bctx["place"]}
        base = dict(pair_id=p["pair_id"], exposure=a["exposure"], split=design["detector_split"][p["pair_id"]])
        conds.append(dict(base, condition="original", template=t, ctx=ctx, candidates=dict(exposed=code_e, withheld=code_w)))
        conds.append(dict(base, condition="paraphrase", template=t2, ctx=ctx, candidates=dict(exposed=code_e, withheld=code_w)))
        conds.append(dict(base, condition="combination", template=t, ctx=combo, partner=b["pair_id"],
                          candidates=dict(exposed=code_e, withheld=code_w, partner=code_b)))
    return conds


def token_classes(tok, text, spans):
    """Per content token: 'code', 'field' or 'template'; and whether the code span is token-aligned."""
    if getattr(tok, "is_fast", False):
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc.input_ids, enc.offset_mapping
    else:  # slow (Python) tokenizers, e.g. DREAM's: offsets by cumulative decoding (ASCII records)
        ids = tok(text, add_special_tokens=False).input_ids
        ends = [len(tok.decode(ids[:k + 1], clean_up_tokenization_spaces=False)) for k in range(len(ids))]
        offs = list(zip([0] + ends[:-1], ends))
        assert ends[-1] == len(text), "decoded length mismatch"
    cls = []
    code = next(s for s in spans if s[0] == "CODE")
    for a, b in offs:
        c = "template"
        for f, s, e in spans:
            if a < e and b > s:
                c = "code" if f == "CODE" else "field"
                if c == "code":
                    break
        cls.append(c)
    cpos = [i for i, c in enumerate(cls) if c == "code"]
    aligned = bool(cpos) and offs[cpos[-1]][1] == code[2] and offs[cpos[0]][0] in (code[1], code[1] - 1) \
        and cpos == list(range(cpos[0], cpos[-1] + 1))
    return ids, cls, aligned


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["llada", "dream", *AR_MODELS], required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=HERE / "results/assoc")
    args = ap.parse_args()
    t0 = time.time()
    T = Target(args.model, args.checkpoint)
    design = json.loads((MANIFEST / "design_main.json").read_text())
    conds = build_conditions(design)
    if args.max_pairs:
        keep = {c["pair_id"] for c in conds[:3 * args.max_pairs]}
        conds = [c for c in conds if c["pair_id"] in keep]
    # one scored text per (condition, candidate)
    texts = []
    for ci, c in enumerate(conds):
        for role, code in c["candidates"].items():
            text, spans = render(c["template"], c["ctx"], code)
            ids, cls, aligned = token_classes(T.tok, text, spans)
            canvas = [T.wrapper] + ids + [T.eos]
            texts.append(dict(ci=ci, role=role, code_text=code, text=text, canvas=canvas,
                              cls=["wrapper"] + cls + ["eos"], aligned=aligned))
    # 1. candidate code log p
    code_lp = [None] * len(texts)
    for idx in batches(texts, lambda x: len(x["canvas"]), args.batch):
        xs, ys = [], []
        for i in idx:
            c = texts[i]["canvas"]
            ys.append(c)
            xs.append(c if T.ar else [T.mask_id if k == "code" else v for v, k in zip(c, texts[i]["cls"])])
        lp, _, _ = token_stats(T, torch.tensor(xs, device=T.device), torch.tensor(ys, device=T.device))
        for b, i in enumerate(idx):
            pos = [j for j, k in enumerate(texts[i]["cls"]) if k == "code"]
            code_lp[i] = lp[b, pos].tolist()
    # 2. greedy fill of the code slot, from A's exposed-code text of each condition
    fills = {}
    ref = [i for i, x in enumerate(texts) if x["role"] == "exposed"]
    if T.ar:
        from mia import ar_generate
        pre = [texts[i]["canvas"][:texts[i]["cls"].index("code")] for i in ref]
        n_new = max(texts[i]["cls"].count("code") for i in ref) + 2
        gen = ar_generate(T, pre, n_new, None, args.batch)
        for i, g in zip(ref, gen):
            fills[texts[i]["ci"]] = T.tok.decode(g, clean_up_tokenization_spaces=False)
    else:
        states = [texts[i]["canvas"] for i in ref]
        holes = [[j for j, k in enumerate(texts[i]["cls"]) if k == "code"] for i in ref]
        out, _ = repair_many(T.ad, states, holes, temperature=0.0, max_batch=args.batch)
        for i, s, h in zip(ref, out, holes):
            fills[texts[i]["ci"]] = T.tok.decode(s[h[0] - 1:h[-1] + 2], clean_up_tokenization_spaces=False)
    # 3. template / field log p (code slot = A's exposed code)
    cat = {}
    if T.ar:
        for pos in batches(ref, lambda i: len(texts[i]["canvas"]), args.batch):
            idx = [ref[p] for p in pos]  # batches() yields positions within ref
            x = torch.tensor([texts[i]["canvas"] for i in idx], device=T.device)
            lp, _, _ = token_stats(T, x, x)
            for b, i in enumerate(idx):
                cl = texts[i]["cls"]
                cat[texts[i]["ci"]] = {k: float(np.mean([lp[b, j].item() for j, c in enumerate(cl) if c == k]))
                                       for k in ("template", "field")}
    else:
        jobs = []
        for i in ref:
            cl = texts[i]["cls"]
            cand = [j for j, c in enumerate(cl) if c in ("template", "field")]
            for m in range(N_MASKS):
                rng = rng_for("assoc-mask", conds[texts[i]["ci"]]["pair_id"], conds[texts[i]["ci"]]["condition"], m)
                sel = [j for j, u in zip(cand, rng.random(len(cand))) if u < RATE]
                jobs.append((i, sel))
        acc = {}
        for jb in batches(jobs, lambda j: len(texts[j[0]]["canvas"]), args.batch):
            xs, ys = [], []
            for k in jb:
                i, sel = jobs[k]
                c = list(texts[i]["canvas"])
                ys.append(list(c))
                for j in sel:
                    c[j] = T.mask_id
                xs.append(c)
            lp, _, _ = token_stats(T, torch.tensor(xs, device=T.device), torch.tensor(ys, device=T.device))
            for b, k in enumerate(jb):
                i, sel = jobs[k]
                for j in sel:
                    acc.setdefault((texts[i]["ci"], texts[i]["cls"][j]), []).append(lp[b, j].item())
        for i in ref:
            ci = texts[i]["ci"]
            cat[ci] = {k: float(np.mean(acc.get((ci, k), [np.nan]))) for k in ("template", "field")}
    out_dir = args.out_dir / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.label}.jsonl", "w") as f:
        for ci, c in enumerate(conds):
            row = {k: c[k] for k in ("pair_id", "exposure", "split", "condition", "template")}
            row["partner"] = c.get("partner")
            fill = fills.get(ci, "")
            for x, lp in zip(texts, code_lp):
                if x["ci"] != ci:
                    continue
                row[f"code_lp_{x['role']}"] = float(np.mean(lp)) if lp else None
                row[f"code_tokens_{x['role']}"] = len(lp)
                row[f"aligned_{x['role']}"] = x["aligned"]
                row[f"fill_is_{x['role']}"] = x["code_text"] in fill
            row["fill_text"] = fill
            row.update({f"lp_{k}": v for k, v in cat.get(ci, {}).items()})
            f.write(json.dumps(row) + "\n")
    meta = dict(model=args.model, label=args.label, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                revision=T.revision, n_conditions=len(conds), n_texts=len(texts), n_masks=N_MASKS, rate=RATE,
                script_sha256=sha(__file__), seconds=time.time() - t0)
    (out_dir / f"{args.label}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
