"""Shared-text cohort: first 16 distinct WikiText-103 validation passages (dataset order)
with 16-48 content tokens under both base tokenizers."""
import json, hashlib, sys
from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyclic.adapters import MODELS, resolve_revision

WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
root = Path.home() / f".cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/{WIKI_REV}/wikitext-103-raw-v1"
path = root / "validation-00000-of-00001.parquet"
toks = {m: AutoTokenizer.from_pretrained(MODELS[m]["repo"], revision=resolve_revision(m), trust_remote_code=True)
        for m in MODELS}
rows, seen = [], set()
lines = pd.read_parquet(path)["text"].tolist()
for index, line in enumerate(lines):
    text = line.strip()
    if not text or text.startswith("=") or text in seen:   # skip blanks and section headings
        continue
    seen.add(text)
    counts = {m: len(t(text, add_special_tokens=False).input_ids) for m, t in toks.items()}
    if all(16 <= c <= 48 for c in counts.values()):
        rows.append(dict(id=f"wiki-val-{index}", row_index=index, text=text, token_counts=counts))
    if len(rows) == 16:
        break
out = Path(__file__).resolve().parent / "data"
out.mkdir(exist_ok=True)
meta = dict(dataset="Salesforce/wikitext", config="wikitext-103-raw-v1", split="validation", revision=WIKI_REV,
            parquet_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            rule="first 16 distinct non-heading lines (stripped) with 16-48 content tokens under both tokenizers",
            tokenizer_revisions={m: resolve_revision(m) for m in MODELS}, passages=rows)
(out / "shared_cohort.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
for r in rows:
    print(r["id"], r["token_counts"], r["text"][:90])
