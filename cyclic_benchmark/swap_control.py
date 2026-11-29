"""Association vs string-familiarity control for Experiment 2 (follow-up: 'association or template?').

For every pair, score log p(code tokens | code masked, intact context) for:
  own       exposed code in its own record                 (Exp 2 quantity)
  foreign   exposed code placed in another pair's record   (same template, same code token count)
  withheld  withheld twin code in its own record
If own ≈ foreign > withheld, the exposure effect is familiarity with the code string, not an
association between the code and its record.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cyclic import adapters  # noqa: E402
from infill import code_logprobs  # noqa: E402

MANIFEST = HERE / "data/manifest_v1"


def span(ad, text, code):
    """Token positions (in the [wrapper]+content+[EOS] canvas) covering the code; None if misaligned."""
    ids = ad.encode(text)
    ends = [len(ad.tokenizer.decode(ids[:k + 1], clean_up_tokenization_spaces=False)) for k in range(len(ids))]
    starts = [0] + ends[:-1]
    a = text.index(code)
    b = a + len(code)
    pos = [i for i, (s, e) in enumerate(zip(starts, ends)) if s < b and e > a]
    if not pos or ends[pos[-1]] != b or starts[pos[0]] not in (a, a - 1):
        return None, ids
    return [1 + i for i in pos], ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["llada", "dream"], required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ad = adapters.load(args.model, checkpoint=args.checkpoint)
    design = json.loads((MANIFEST / "design_main.json").read_text())
    pairs = [json.loads(line) for line in open(MANIFEST / "twins.jsonl")]
    eos = ad.tokenizer.eos_token_id
    rng = random.Random("swap-control")
    groups = {}
    for p in pairs:
        groups.setdefault((p["template"], p["tokens"][args.model]["code_tokens"]), []).append(p)
    rows, canv, holes, codes = [], [], [], []
    for p in pairs:
        a = design["assignment"][p["pair_id"]]
        exp_v, wh_v = p["variants"][a["exposed_variant"]], p["variants"][1 - a["exposed_variant"]]
        host = rng.choice([q for q in groups[(p["template"], p["tokens"][args.model]["code_tokens"])]
                           if q["pair_id"] != p["pair_id"]])
        host_text = host["variants"][0]["text"].replace(host["variants"][0]["code"], exp_v["code"])
        for kind, text, code in (("own", exp_v["text"], exp_v["code"]), ("foreign", host_text, exp_v["code"]),
                                 ("withheld", wh_v["text"], wh_v["code"])):
            pos, ids = span(ad, text, code)
            if pos is None:
                continue
            canv.append([ad.wrapper_id] + ids + [eos])
            holes.append(pos)
            codes.append(pos)
            rows.append(dict(pair_id=p["pair_id"], exposure=a["exposure"], kind=kind, host=host["pair_id"]
                             if kind == "foreign" else p["pair_id"]))
    lps = code_logprobs(ad, canv, holes, codes)
    for r, lp in zip(rows, lps):
        r["mean_code_logprob"] = float(np.mean(lp))
        r["token_logprobs"] = lp
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(dict(label=args.label, model=args.model, **r)) + "\n")
    print(args.out, len(rows))


if __name__ == "__main__":
    main()
