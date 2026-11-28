#!/usr/bin/env python3
"""Prepare a fresh article-disjoint SQuAD 2.0 train split for answerability gating."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
RAW = DATA / "squad2_train_v2.0.json"
EXPECTED_SHA = "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002"


def rank(tag, value):
    return hashlib.sha256(f"squad2-gate-v1:{tag}:{value}".encode()).digest()


def write(path, rows):
    blob = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                   for r in sorted(rows, key=lambda r: r["id"]))
    path.write_text(blob)
    print(path.relative_to(ROOT), len(rows), hashlib.sha256(blob.encode()).hexdigest())


def main():
    blob = RAW.read_bytes()
    source_sha = hashlib.sha256(blob).hexdigest()
    if source_sha != EXPECTED_SHA:
        raise ValueError(f"official train hash mismatch: {source_sha}")
    articles = json.loads(blob)["data"]
    if len(articles) < 300:
        raise ValueError("unexpectedly few train articles")
    items = []
    for article in articles:
        title = article["title"]
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                impossible = bool(qa["is_impossible"])
                aliases = sorted({a["text"] for a in qa["answers"] if a["text"].strip()})
                if impossible == bool(aliases):
                    raise ValueError(f"answerability mismatch: {qa['id']}")
                items.append({"id": qa["id"], "title": title,
                              "context": paragraph["context"], "question": qa["question"],
                              "answers": aliases, "is_impossible": impossible,
                              "source_url": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",
                              "source_sha256": source_sha})
    if len(items) < 100000 or len({r["id"] for r in items}) != len(items):
        raise ValueError("wrong train question count or duplicate IDs")
    pilot_titles = {a["title"] for a in articles if rank("article", a["title"])[0] < 32}
    if not 20 <= len(pilot_titles) <= 100:
        raise ValueError("unexpected pilot article count")

    def choose(rows, n, tag):
        rows = list(rows)
        out = []
        for impossible in (False, True):
            group = sorted((r for r in rows if r["is_impossible"] == impossible),
                           key=lambda r: rank(tag, r["id"]))
            if len(group) < n:
                raise ValueError(f"too few {tag} items of class {impossible}")
            out.extend(group[:n])
        return out

    pilot = choose((r for r in items if r["title"] in pilot_titles), 100, "pilot")
    confirm = choose((r for r in items if r["title"] not in pilot_titles), 500, "confirm")
    if {r["title"] for r in pilot} & {r["title"] for r in confirm}:
        raise ValueError("pilot/confirm article overlap")
    write(DATA / "squad2_gate_pilot_200.jsonl", pilot)
    write(DATA / "squad2_gate_confirm_1000.jsonl", confirm)
    print("articles", len(articles), "pilot", len({r["title"] for r in pilot}),
          "confirm", len({r["title"] for r in confirm}))


if __name__ == "__main__":
    main()
