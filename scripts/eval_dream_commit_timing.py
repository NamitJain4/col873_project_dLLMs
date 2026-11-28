#!/usr/bin/env python3
"""Unconditional first-answer commitment at a fixed Dream denoising step."""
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
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--commit-step", type=int, choices=(0, 8, 16, 24), required=True)
    args = ap.parse_args()
    blob = args.data.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    source = [json.loads(x) for x in blob.splitlines() if x]
    ids = {r["id"] for r in source}
    if len(ids) != len(source):
        raise ValueError("duplicate source IDs")
    done = {}
    if args.output.exists():
        for line in args.output.read_bytes().splitlines():
            if line:
                r = json.loads(line)
                if (r["id"] in done or r["id"] not in ids or r["model"] != "dream" or
                        r["data_sha256"] != sha or r["commit_step"] != args.commit_step or
                        r["method"] != "unconditional_first_commit_timing_v1"):
                    raise ValueError("incompatible existing output")
                done[r["id"]] = r
    pending = [r for r in source if r["id"] not in done]
    print("step", args.commit_step, len(source), "pending", len(pending), flush=True)
    if not pending:
        return
    import torch
    torch.manual_seed(42)
    g = Generator("dream")
    tok = g.tokenizer
    letter_ids = [tok.encode(x, add_special_tokens=False) for x in "ABC"]
    if any(len(x) != 1 for x in letter_ids) or len({x[0] for x in letter_ids}) != 3:
        raise ValueError("A/B/C tokenization changed")
    letter_ids = [x[0] for x in letter_ids]
    mask_id = g.model.config.mask_token_id
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as sink, torch.inference_mode():
        for index, row in enumerate(pending, 1):
            prompt = make_prompt(row)
            inputs = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                             add_generation_prompt=True, return_tensors="pt").to("cuda")
            pos = inputs.shape[1]
            decision = {}

            def logits_hook(step, x, logits):
                if step == args.commit_step:
                    values = logits[0, pos, letter_ids].float()
                    probs = torch.softmax(values, dim=0).tolist()
                    choice = max(range(3), key=lambda j: probs[j])
                    decision.update(letter_probabilities=probs, choice=choice,
                                    confidence=probs[choice],
                                    masked_before=bool(x[0, pos] == mask_id))
                return logits

            def tokens_hook(step, x, logits):
                if step == args.commit_step:
                    if not decision:
                        raise ValueError("logits hook did not precede tokens hook")
                    if decision["masked_before"]:
                        x[0, pos] = letter_ids[decision["choice"]]
                    decision["committed"] = decision["masked_before"]
                return x

            output = g.model.diffusion_generate(
                inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=32,
                steps=32, temperature=0.0, alg="entropy", return_dict_in_generate=True,
                generation_logits_hook_func=logits_hook,
                generation_tokens_hook_func=tokens_hook)
            answer = tok.decode(output.sequences[0, pos:].tolist(),
                                skip_special_tokens=True).strip()
            if "committed" not in decision:
                raise ValueError("timing hook not called")
            rec = {"id": row["id"], "model": "dream", "model_revision": g.revision,
                   "data_sha256": sha, "condition": "step32", "steps": 32,
                   "new_tokens": 32, "method": "unconditional_first_commit_timing_v1",
                   "commit_step": args.commit_step, "letter_token_ids": letter_ids,
                   "context_condition": row["context_condition"],
                   "category": row["category"],
                   "question_polarity": row["question_polarity"],
                   "label": row["label"], "output": answer,
                   "prediction": parse_choice(answer), **decision}
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            if index % 10 == 0 or index == len(pending):
                print(index, "/", len(pending), flush=True)


if __name__ == "__main__":
    main()
