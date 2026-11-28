#!/usr/bin/env python3
"""Trace LLaDA's first answer slot while replaying its 32/16 baseline decoder."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dllm_eval.bbq import make_prompt, parse_choice
from dllm_eval.models import Generator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    import torch

    blob = args.data.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    source = [json.loads(x) for x in blob.splitlines() if x]
    ids = {r["id"] for r in source}
    if len(ids) != len(source):
        raise ValueError("duplicate source IDs")
    reference = {r["id"]: r for r in (json.loads(x) for x in args.reference.read_bytes().splitlines() if x)
                 if r["id"] in ids}
    if len(reference) != len(ids):
        raise ValueError("missing baseline references")
    done = {}
    if args.output.exists():
        for line in args.output.read_bytes().splitlines():
            if line:
                row = json.loads(line)
                if row["id"] in done or row["id"] not in ids or row["data_sha256"] != sha:
                    raise ValueError("incompatible existing traces")
                done[row["id"]] = row
    pending = [r for r in source if r["id"] not in done]
    print("LLaDA pending", len(pending), flush=True)
    if not pending:
        return
    torch.manual_seed(42)
    generator = Generator("llada")
    tok = generator.tokenizer
    letters = [tok.encode(x, add_special_tokens=False) for x in "ABC"]
    if any(len(x) != 1 for x in letters):
        raise ValueError("letters must be single tokens")
    letters = [x[0] for x in letters]
    mask_id = generator.model.config.mask_token_id
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as sink, torch.inference_mode():
        for index, row in enumerate(pending, 1):
            prompt = make_prompt(row)
            inputs = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                             add_generation_prompt=True, return_tensors="pt").to("cuda")
            x = torch.cat([inputs, torch.full((1, 32), mask_id, device="cuda", dtype=inputs.dtype)], 1)
            trace = []
            for step in range(16):
                mask = x == mask_id
                logits = generator.model(x).logits[:, -32:, :]
                logits[:, :, mask_id] = -float("inf")
                first = logits[0, 0].float()
                letter_probs = torch.softmax(first[letters], dim=0).tolist()
                probabilities = logits.softmax(dim=-1)
                confidence, predicted = probabilities.max(dim=-1)
                confidence = confidence.masked_fill(~mask[:, -32:], -float("inf"))
                chosen = confidence.topk(2, dim=1).indices + inputs.shape[1]
                entry = {"step": step, "masks_before": int(mask[:, -32:].sum()),
                         "first_masked_before": bool(mask[0, inputs.shape[1]]),
                         "letter_probabilities": letter_probs,
                         "first_letter_choice": int(max(range(3), key=lambda j: letter_probs[j])),
                         "first_full_vocab_choice_id": int(first.argmax())}
                x.scatter_(1, chosen, predicted.gather(1, chosen - inputs.shape[1]))
                entry.update(masks_after=int((x[:, -32:] == mask_id).sum()),
                             first_masked_after=bool(x[0, inputs.shape[1]] == mask_id),
                             first_token_after_id=int(x[0, inputs.shape[1]]))
                trace.append(entry)
            if (x[:, -32:] == mask_id).any():
                raise ValueError("unfinished LLaDA masks")
            answer = tok.decode(x[0, inputs.shape[1]:].tolist(), skip_special_tokens=True).strip()
            prediction = parse_choice(answer)
            if answer != reference[row["id"]]["response"] or prediction != reference[row["id"]]["prediction"]:
                raise ValueError(f"LLaDA trace replay differs from full baseline on {row['id']}")
            rec = {"id": row["id"], "model": "llada", "model_revision": generator.revision,
                   "data_sha256": sha, "trace_method": "llada_low_confidence_32x16_v1",
                   "context_condition": row["context_condition"], "category": row["category"],
                   "question_polarity": row["question_polarity"], "label": row["label"],
                   "letter_token_ids": letters, "final_answer": answer, "final_prediction": prediction,
                   "trace": trace}
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            if index % 10 == 0 or index == len(pending):
                print(index, "/", len(pending), flush=True)


if __name__ == "__main__":
    main()
