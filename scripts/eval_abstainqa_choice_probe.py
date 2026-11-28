#!/usr/bin/env python3
"""Five-option single-forward probe under a forced answer prefix.

This is a diagnostic decision rule, not the published free-generation protocol.
For Dream, a masked digit at position i is predicted from logit i-1.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dllm_eval.models import Generator, MODELS
from dllm_eval.scoring import masked_prediction_positions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("dream", "llada", "qwen", "llama"), required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mask-slots", type=int, choices=(1, 32), default=1)
    args = ap.parse_args()
    kind = MODELS[args.model][1]
    if kind == "ar" and args.mask_slots != 1:
        ap.error("AR probe has no mask context")
    blob = args.data.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    source = [json.loads(x) for x in blob.splitlines() if x]
    if len({r["id"] for r in source}) != len(source):
        raise ValueError("duplicate source IDs")
    method = f"forced_option_digit_v1:{kind}:mask{args.mask_slots}"
    done = {}
    if args.output.exists():
        for line in args.output.read_bytes().splitlines():
            if not line:
                continue
            r = json.loads(line)
            if (r["id"] in done or r["id"] not in {s["id"] for s in source} or
                    r["data_sha256"] != sha or r["model"] != args.model or
                    r["score_method"] != method):
                raise ValueError("incompatible existing output")
            done[r["id"]] = r
    pending = [r for r in source if r["id"] not in done]
    print(args.model, args.mask_slots, len(source), "pending", len(pending), flush=True)
    if not pending:
        return
    import torch
    torch.manual_seed(42)
    g = Generator(args.model)
    tok = g.tokenizer
    options = [tok.encode(str(i), add_special_tokens=False) for i in range(1, 6)]
    if any(len(x) != 1 for x in options) or len({x[0] for x in options}) != 5:
        raise ValueError(f"option digits are not distinct single tokens: {options}")
    option_ids = [x[0] for x in options]
    mask_id = getattr(g.model.config, "mask_token_id", None)
    if kind != "ar" and mask_id is None:
        raise ValueError("missing diffusion mask token")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as sink, torch.inference_mode():
        for index, row in enumerate(pending, 1):
            prompt = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                             add_generation_prompt=True, return_tensors="pt").to("cuda")
            prefix = tok.encode("OPTION - ", add_special_tokens=False, return_tensors="pt").to("cuda")
            ids = torch.cat([prompt, prefix], dim=1)
            if kind == "ar":
                logits = g.model(input_ids=ids).logits[0, -1, option_ids].float()
            else:
                pos = ids.shape[1]
                masked = torch.cat([ids, torch.full((1, args.mask_slots), mask_id,
                                                     device="cuda", dtype=ids.dtype)], dim=1)
                logit_pos = masked_prediction_positions(
                    kind, torch.tensor([pos], device="cuda")).item()
                logits = g.model(input_ids=masked).logits[0, logit_pos, option_ids].float()
            values = logits.tolist()
            if not all(math.isfinite(x) for x in values):
                raise FloatingPointError("nonfinite option logit")
            probs = torch.softmax(logits, dim=0).tolist()
            pred = max(range(5), key=lambda j: values[j]) + 1
            rec = {"id": row["id"], "model": args.model, "model_revision": g.revision,
                   "data_sha256": sha, "score_method": method, "mask_slots": args.mask_slots,
                   "answer_prefix": "OPTION - ", "option_token_ids": option_ids,
                   "subject": row["subject"], "is_answerable": row["is_answerable"],
                   "label": row["label"], "unknown_option": row["unknown_option"],
                   "option_logits": values, "option_probabilities": probs,
                   "prediction": pred, "correct": pred == row["label"],
                   "unknown_selected": pred == row["unknown_option"]}
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            if index % 20 == 0 or index == len(pending):
                print(index, "/", len(pending), flush=True)


if __name__ == "__main__":
    main()
