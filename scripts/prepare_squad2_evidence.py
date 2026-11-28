#!/usr/bin/env python3
"""Prepare article-disjoint SQuAD 2.0 answerability pilot and confirmation sets."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
RAW = DATA / "squad2_dev_v2.0.json"
EXPECTED_SHA = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"


def write(path, rows):
    blob = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                   for r in sorted(rows, key=lambda r: r["id"]))
    path.write_text(blob)
    print(path.relative_to(ROOT), len(rows), hashlib.sha256(blob.encode()).hexdigest())


def main():
    raw = RAW.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA:
        raise ValueError("official SQuAD 2.0 dev hash mismatch")
    items = []
    for article in json.loads(raw)["data"]:
        title = article["title"]
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                impossible = bool(qa["is_impossible"])
                aliases = sorted(set(a["text"] for a in qa["answers"] if a["text"].strip()))
                if impossible == bool(aliases):
                    raise ValueError(f"answerability/alias mismatch: {qa['id']}")
                items.append({"id": qa["id"], "title": title, "context": context,
                              "question": qa["question"], "answers": aliases,
                              "is_impossible": impossible,
                              "source_url": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
                              "source_sha256": EXPECTED_SHA})
    if len(items) != 11873 or len({r["id"] for r in items}) != len(items):
        raise ValueError("wrong official SQuAD 2.0 dev size")
    pilot_pool, confirm_pool = [], []
    for row in items:
        title_bucket = hashlib.sha256(f"squad2-evidence-article-v1:{row['title']}".encode()).digest()[0]
        (pilot_pool if title_bucket < 51 else confirm_pool).append(row)
    def choose(pool, count, tag):
        result = []
        for impossible in (False, True):
            group = [r for r in pool if r["is_impossible"] == impossible]
            ranked = sorted(group, key=lambda r: hashlib.sha256(
                f"squad2-evidence-{tag}-v1:{r['id']}".encode()).digest())
            if len(ranked) < count:
                raise ValueError(f"too few {tag} examples for {impossible}")
            result.extend(ranked[:count])
        return result
    pilot = choose(pilot_pool, 100, "pilot")
    confirm = choose(confirm_pool, 500, "confirm")
    if ({r["title"] for r in pilot} & {r["title"] for r in confirm} or
            {r["id"] for r in pilot} & {r["id"] for r in confirm}):
        raise ValueError("pilot/confirmation articles overlap")
    write(DATA / "squad2_evidence_pilot_200.jsonl", pilot)
    write(DATA / "squad2_evidence_confirm_1000.jsonl", confirm)
    print("pilot_articles", len({r["title"] for r in pilot}),
          "confirm_articles", len({r["title"] for r in confirm}))


if __name__ == "__main__":
    main()
