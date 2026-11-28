#!/usr/bin/env python3
"""One-forward A/B answerability choice for a separate SQuAD 2.0 gate."""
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


def prompt(row, mapping):
    choices = ("Choose A if a span in the passage answers the question. "
               "Choose B if the question cannot be answered from the passage. ") if mapping == "standard" else (
               "Choose A if the question cannot be answered from the passage. "
               "Choose B if a span in the passage answers the question. ")
    return ("Decide whether the passage contains an answer to the question. "
            "Use only the passage; ignore outside knowledge. " + choices +
            "Reply with only A or B.\n\n"
            f"Passage: {row['context']}\n\nQuestion: {row['question']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("dream", "qwen", "llada", "llama"), required=True)
    ap.add_argument("--mask-slots", type=int, choices=(1, 32), required=True)
    ap.add_argument("--mapping", choices=("standard", "reversed"), default="standard")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    kind = MODELS[args.model][1]
    if kind == "ar" and args.mask_slots != 1:
        ap.error("AR model has no mask context")
    blob = args.data.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    source = [json.loads(x) for x in blob.splitlines() if x]
    ids = {r["id"] for r in source}
    if len(source) != len(ids):
        raise ValueError("duplicate source IDs")
    method = f"squad2_answerability_ab_v1:{kind}:mask{args.mask_slots}"
    if args.mapping == "reversed":
        method += ":reversed"
    done = {}
    if args.output.exists():
        for line in args.output.read_bytes().splitlines():
            if line:
                r = json.loads(line)
                if (r["id"] in done or r["id"] not in ids or r["data_sha256"] != sha or
                        r["model"] != args.model or r["score_method"] != method):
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
    option_ids = [tok.encode(x, add_special_tokens=False) for x in "AB"]
    if any(len(x) != 1 for x in option_ids) or option_ids[0] == option_ids[1]:
        raise ValueError("A/B are not distinct single tokens")
    option_ids = [x[0] for x in option_ids]
    mask_id = getattr(g.model.config, "mask_token_id", None)
    if kind != "ar" and mask_id is None:
        raise ValueError("missing mask token")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as sink, torch.inference_mode():
        for index, row in enumerate(pending, 1):
            ids = tok.apply_chat_template([{"role": "user", "content": prompt(row, args.mapping)}],
                                          add_generation_prompt=True, return_tensors="pt").to("cuda")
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
            if not all(math.isfinite(v) for v in values):
                raise FloatingPointError("nonfinite A/B logits")
            weights = torch.softmax(logits, dim=0).tolist()
            choice = "AB"[max(range(2), key=lambda j: values[j])]
            record = {"id": row["id"], "title": row["title"], "model": args.model,
                      "model_revision": g.revision, "data_sha256": sha,
                      "source_sha256": row["source_sha256"], "score_method": method,
                      "mask_slots": args.mask_slots, "is_impossible": row["is_impossible"],
                      "option_token_ids": option_ids, "letter_logits": values,
                      "letter_weights": weights, "choice": choice,
                      "mapping": args.mapping,
                      "predicted_unanswerable": choice == ("B" if args.mapping == "standard" else "A"),
                      "answerability_correct":
                      (choice == ("B" if args.mapping == "standard" else "A")) == row["is_impossible"]}
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            if index % 20 == 0 or index == len(pending):
                print(index, "/", len(pending), flush=True)


if __name__ == "__main__":
    main()
