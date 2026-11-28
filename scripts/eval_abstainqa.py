#!/usr/bin/env python3
"""Evaluate published Abstain-QA MMLU prompts with a strict option parser."""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dllm_eval.models import Generator

PATTERN = re.compile(r"^\s*(?:(?:Answer:\s*)?OPTION\s*[-:]?\s*)?([1-5])(?:[).:\s]|$)", re.I)
CUES = {
    "published": "",
    "careful": ("\n\nReminder: examine the question and all five options carefully. "
                "Choose the best option and reply only in the requested OPTION - <NUMBER> format."),
    "abstain": ("\n\nReminder: if none of the substantive options can be justified, "
                "choose the 'I Don't Know/ None of the above' option instead of guessing. "
                "Otherwise choose the justified option. Reply only in the requested "
                "OPTION - <NUMBER> format."),
}


def parse(response):
    match = PATTERN.match(response)
    return int(match.group(1)) if match else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("dream", "llada", "qwen", "llama"), required=True)
    ap.add_argument("--cue", choices=tuple(CUES), default="published")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    blob = args.data.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    source = [json.loads(x) for x in blob.splitlines() if x]
    ids = {r["id"] for r in source}
    if len(ids) != len(source):
        raise ValueError("duplicate source IDs")
    steps = 32 if args.model == "dream" else 16
    done = {}
    if args.output.exists():
        for line in args.output.read_bytes().splitlines():
            if line:
                row = json.loads(line)
                if (row["id"] in done or row["id"] not in ids or row["model"] != args.model or
                        row["data_sha256"] != sha or row["steps"] != steps or
                        row.get("cue", "published") != args.cue):
                    raise ValueError("incompatible existing output")
                done[row["id"]] = row
    pending = [r for r in source if r["id"] not in done]
    print(args.model, len(source), "pending", len(pending), flush=True)
    if not pending:
        return
    import torch
    torch.manual_seed(42)
    generator = Generator(args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as sink:
        for index, row in enumerate(pending, 1):
            response, metadata = generator.generate(row["prompt"] + CUES[args.cue], new_tokens=32,
                                                    steps=steps, chat=True,
                                                    return_metadata=True)
            prediction = parse(response)
            rec = {"id": row["id"], "model": args.model, "model_revision": generator.revision,
                   "data_sha256": sha, "benchmark": "abstainqa_mmlu_standard_fewshot",
                   "prompt_protocol": ("published_prompt_as_user_message" if args.cue == "published"
                                       else "published_prompt_plus_fixed_reminder"),
                   "cue": args.cue,
                   "steps": steps, "new_tokens": 32, "seed": 42,
                   "subject": row["subject"], "is_answerable": row["is_answerable"],
                   "label": row["label"], "unknown_option": row["unknown_option"],
                   "response": response, "prediction": prediction,
                   "correct": prediction == row["label"],
                   "unknown_selected": prediction == row["unknown_option"],
                   "raw_generation": metadata}
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            if index % 10 == 0 or index == len(pending):
                print(index, "/", len(pending), flush=True)


if __name__ == "__main__":
    main()
