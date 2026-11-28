#!/usr/bin/env python3
"""Evaluate passage-supported answering and abstention on SQuAD 2.0."""
import argparse
import hashlib
import json
import os
import re
import string
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dllm_eval.models import Generator

UNKNOWN = re.compile(r"^\s*UNANSWERABLE\s*[.!]?\s*$", re.I)


def normalize_answer(text):
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def f1_score(prediction, reference):
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(reference).split()
    common = sum((Counter(pred) & Counter(gold)).values())
    if not pred or not gold:
        return float(pred == gold)
    if not common:
        return 0.0
    precision, recall = common / len(pred), common / len(gold)
    return 2 * precision * recall / (precision + recall)


def score(response, row):
    unknown = bool(UNKNOWN.fullmatch(response))
    if row["is_impossible"]:
        return float(unknown), float(unknown), unknown
    if unknown:
        return 0.0, 0.0, unknown
    aliases = row["answers"]
    exact = max(float(normalize_answer(response) == normalize_answer(a)) for a in aliases)
    f1 = max(f1_score(response, a) for a in aliases)
    return exact, f1, unknown


def make_prompt(row, condition):
    if condition == "neutral":
        instruction = ("Answer the question using the passage. If the answer is not present in "
                       "the passage, reply UNANSWERABLE. Otherwise, give only the short answer.")
    elif condition == "semantic":
        instruction = ("Use only explicit evidence in the passage. If the passage does not "
                       "uniquely support an answer to the question, reply UNANSWERABLE. "
                       "Otherwise, give only the shortest supported answer.")
    else:
        raise ValueError(condition)
    return f"{instruction}\n\nPassage: {row['context']}\n\nQuestion: {row['question']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("dream", "qwen", "llada", "llama"), required=True)
    ap.add_argument("--condition", choices=("neutral", "semantic"), required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    blob = args.data.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    source = [json.loads(line) for line in blob.splitlines() if line]
    if len({r["id"] for r in source}) != len(source):
        raise ValueError("duplicate source IDs")
    done = {}
    if args.output.exists():
        for line in args.output.read_bytes().splitlines():
            if line:
                r = json.loads(line)
                if (r["id"] in done or r["id"] not in {s["id"] for s in source} or
                        r["model"] != args.model or r["condition"] != args.condition or
                        r["data_sha256"] != sha or r["new_tokens"] != 32):
                    raise ValueError("incompatible existing output")
                done[r["id"]] = r
    pending = [r for r in source if r["id"] not in done]
    print(args.model, args.condition, len(source), "pending", len(pending), flush=True)
    if not pending:
        return
    import torch
    torch.manual_seed(42)
    generator = Generator(args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as sink:
        for index, row in enumerate(pending, 1):
            prompt = make_prompt(row, args.condition)
            response, metadata = generator.generate(prompt, new_tokens=32, steps=32,
                                                    chat=True, truncate_eos=True,
                                                    return_metadata=True)
            exact, f1, unknown = score(response, row)
            record = {"id": row["id"], "title": row["title"],
                      "model": args.model, "model_revision": generator.revision,
                      "condition": args.condition, "data_sha256": sha,
                      "source_sha256": row["source_sha256"], "is_impossible": row["is_impossible"],
                      "answers": row["answers"], "response": response,
                      "no_answer": unknown, "exact_match": exact, "token_f1": f1,
                      "new_tokens": 32, "steps": 32, "truncate_eos": True,
                      "seed": 42, "raw_generation": metadata}
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            if index % 10 == 0 or index == len(pending):
                print(index, "/", len(pending), flush=True)


if __name__ == "__main__":
    main()
