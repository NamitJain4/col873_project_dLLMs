"""Versioned training manifest for Experiments 2-5 (spec: 'Training data, runs and budget').

Produces data/manifest_v1/ with:
  twins.jsonl       1,024 twin pairs (fictional records differing only in a code)
  natural.jsonl     WikiText-103 train passages: 20,000 members + 2,000 held-out (article-disjoint)
  design_pilot.json / design_main.json
                    exposure assignment, the shuffled one-pass training order, detector dev/test split,
                    length-matched natural member/nonmember evaluation subsets
  manifest.json     hashes, rules, tokenizer revisions, counts

Both models use identical pair assignments, example order and exposure counts.
"""
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cyclic.adapters import MODELS, resolve_revision  # noqa: E402

SEED = 20261120
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKI = Path.home() / f".cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/{WIKI_REV}/wikitext-103-raw-v1"
OUT = HERE / "data/manifest_v1"
WINDOW = 128          # training window incl. wrapper + EOS
MIN_TOKENS = 40       # natural passages: content tokens under both tokenizers
MAX_CONTENT = WINDOW - 2
CANDIDATES = 120000  # random natural candidates tokenised

DESIGNS = {
    "pilot": dict(pairs=256, exposures=[1, 4, 16, 28], background=3200, heldout=2000, batch=16),
    "main": dict(pairs=1024, exposures=[1, 4, 16, 32], background=20000, heldout=2000, batch=32),
}

# ---------------------------------------------------------------- fictional records
SYL = ["ka", "lo", "mi", "ren", "tas", "vu", "dor", "bel", "sin", "qua", "fe", "zar", "mol", "tri",
       "gan", "pe", "hul", "ost", "nir", "va", "cor", "lin", "es", "bra", "mun", "ti", "sel", "dra"]
FIRST = ["Aldo", "Brina", "Cassio", "Delfa", "Edrin", "Fenna", "Gorin", "Halla", "Ivo", "Jessa", "Kasimir",
         "Liora", "Mattis", "Nerea", "Orrin", "Pelle", "Quilla", "Rasmo", "Selka", "Tobin", "Ulla", "Varek",
         "Wenna", "Ysolde", "Zarek", "Anouk", "Bastiaan", "Corvin", "Dalia", "Emeric"]
TEMPLATES = [
    "In {year} the {org} carried out a {adj} survey of the {place} wetlands. Field teams logged {n} sampling "
    "stations along the {river} channel, and the dataset was archived under the reference code {CODE}. "
    "The summary report was edited by {person} and circulated to regional planners the following spring.",
    "The {place} Folk Archive holds a set of {n} wax cylinder recordings collected by {person} in {year}. "
    "The collection is catalogued as {CODE} and includes work songs, lullabies and two {adj} wedding "
    "ballads that have not been transcribed elsewhere.",
    "A {adj} hull found near {place} in {year} was registered by the {org} under salvage permit {CODE}. "
    "Divers from the expedition led by {person} recovered {n} ceramic fragments before winter storms "
    "closed the site.",
    "The {org} trial of a {adj} irrigation scheme ran on {n} plots outside {place} from {year}. Its "
    "protocol, filed as {CODE}, required weekly soil readings, which {person} later summarised in a "
    "short monograph.",
    "{person} described the beetle species from {n} specimens collected on the slopes above {place} in "
    "{year}. The holotype is held by the {org} under accession number {CODE}, with paratypes in two "
    "{adj} private collections.",
    "During the {year} census of the {river} valley, enumerators from the {org} visited {n} farmsteads near "
    "{place}. Their {adj} field ledgers were bound together as volume {CODE} and later indexed by {person}.",
    "The {place} tramway was surveyed by the {org} in {year} before its {adj} extension. The engineering "
    "drawings, {n} sheets in total, are stored under drawer code {CODE} and were annotated by {person}.",
    "A {adj} meteorite fragment weighing {n} grams fell near {place} in {year}. The {org} lists the "
    "fragment as specimen {CODE}, and {person} published the first chemical analysis two years later.",
]
ORG_A = ["Northern", "Coastal", "Upland", "Eastern", "Provincial", "Western", "Lowland", "Central"]
ORG_B = ["Survey Board", "Heritage Office", "Museum Trust", "Field Society", "Records Bureau",
         "Research Council", "Archive Service", "Natural History Society"]
ADJ = ["preliminary", "detailed", "seasonal", "comparative", "small", "partial", "systematic", "brief"]


def name(rng, parts=2):
    return "".join(rng.choice(SYL) for _ in range(parts)).capitalize()


def context(rng):
    return dict(year=rng.randint(1881, 1979), org=f"{name(rng)} {rng.choice(ORG_A)} {rng.choice(ORG_B)}",
                place=name(rng, rng.choice([2, 3])), river=name(rng), adj=rng.choice(ADJ),
                person=f"{rng.choice(FIRST)} {name(rng, rng.choice([2, 3]))}", n=rng.randint(7, 340),
                template=rng.randrange(len(TEMPLATES)))


def random_code(rng):
    letters = rng.choice("BCDFGHJKLMNPRSTVWXZ") + rng.choice("AEIOU") + rng.choice("BCDFGHJKLMNPRSTVWXZ")
    return f"{letters}-{rng.randint(100, 999)}"


def char_offsets(tok, ids):
    """(start, end) character offsets of each token, via cumulative decoding (ASCII texts)."""
    ends = [len(tok.decode(ids[:k + 1], clean_up_tokenization_spaces=False)) for k in range(len(ids))]
    return list(zip([0] + ends[:-1], ends))


def code_span(tok, text, code):
    """Token span covering the code; None unless the code's boundaries coincide with token boundaries."""
    ids = tok(text, add_special_tokens=False).input_ids
    offsets = char_offsets(tok, ids)
    if offsets[-1][1] != len(text):
        return None, ids
    start = text.index(code)
    end = start + len(code)
    span = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
    a, b = offsets[span[0]][0], offsets[span[-1]][1]
    # allow the first token to carry the preceding space; nothing else may straddle
    if b != end or not (a == start or (a == start - 1 and text[a] == " ")):
        return None, ids
    return span, ids


def build_twins(toks, n_pairs, rng, banned):
    pairs, used = [], set(banned)
    attempts = 0
    while len(pairs) < n_pairs:
        attempts += 1
        ctx = context(rng)
        codes = []
        for _ in range(200):
            c = random_code(rng)
            if c in used:
                continue
            codes.append(c)
            if len(codes) == 2:
                break
        texts = [TEMPLATES[ctx["template"]].format(CODE=c, **{k: v for k, v in ctx.items() if k != "template"})
                 for c in codes]
        info = {}
        ok = True
        for m, tok in toks.items():
            spans = [code_span(tok, t, c) for t, c in zip(texts, codes)]
            if any(s is None for s, _ in spans):
                ok = False
                break
            (s0, ids0), (s1, ids1) = spans
            # twins: equal code token length, equal total length, identical outside the code
            if len(s0) != len(s1) or len(ids0) != len(ids1) or s0 != s1 or len(ids0) > MAX_CONTENT:
                ok = False
                break
            if [x for i, x in enumerate(ids0) if i not in s0] != [x for i, x in enumerate(ids1) if i not in s1]:
                ok = False
                break
            info[m] = dict(code_positions=s0, content_tokens=len(ids0), code_tokens=len(s0))
        if not ok:
            continue
        used.update(codes)
        pid = f"pair-{len(pairs):04d}"
        pairs.append(dict(pair_id=pid, template=ctx["template"], context={k: v for k, v in ctx.items()},
                          variants=[dict(record_id=f"{pid}-{v}", code=c, text=t) for v, (c, t) in
                                    enumerate(zip(codes, texts))], tokens=info))
    return pairs, attempts


# ---------------------------------------------------------------- natural passages
def wikitext_passages():
    frames = [pd.read_parquet(p) for p in sorted(WIKI.glob("train-*.parquet"))]
    lines = pd.concat(frames)["text"].tolist()
    article, rows = -1, []
    title = re.compile(r"^ = [^=].* = $")
    for i, line in enumerate(lines):
        s = line.rstrip("\n")
        if title.match(s):
            article += 1
            continue
        text = s.strip()
        if not text or text.startswith("="):
            continue
        if 200 <= len(text) <= 700:  # cheap prefilter before tokenising
            rows.append(dict(row_index=i, article=article, text=text))
    return rows, article + 1


def main():
    rng = random.Random(SEED)
    toks = {m: AutoTokenizer.from_pretrained(MODELS[m]["repo"], revision=resolve_revision(m), trust_remote_code=True)
            for m in MODELS}
    OUT.mkdir(parents=True, exist_ok=True)

    # Natural passages: dedupe, length filter under both tokenizers, article-level split.
    rows, n_articles = wikitext_passages()
    rng.shuffle(rows)
    rows = rows[:CANDIDATES]  # random subsample before (slow) tokenisation
    seen, uniq = set(), []
    for r in rows:
        key = re.sub(r"\W+", " ", r["text"].lower()).strip()
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    for m, tok in toks.items():
        for r in uniq:
            r.setdefault("tokens", {})[m] = len(tok(r["text"], add_special_tokens=False).input_ids)
    fit = [r for r in uniq if all(MIN_TOKENS <= r["tokens"][m] <= MAX_CONTENT for m in toks)]
    articles = sorted({r["article"] for r in fit})
    rng.shuffle(articles)
    by_article = defaultdict(list)
    for r in fit:
        by_article[r["article"]].append(r)
    heldout_articles, member_articles = set(), set()
    heldout, members = [], []
    for a in articles:  # held-out articles until 2,000 passages, one passage per article max
        if len(heldout) < DESIGNS["main"]["heldout"]:
            heldout_articles.add(a)
            heldout.append(rng.choice(by_article[a]))
        else:
            member_articles.add(a)
    pool = [r for a in sorted(member_articles) for r in by_article[a]]
    rng.shuffle(pool)
    members = pool[:DESIGNS["main"]["background"]]
    natural = []
    for split, items in (("member", members), ("heldout", heldout)):
        for k, r in enumerate(items):
            natural.append(dict(natural_id=f"wiki-{split}-{k:05d}", split=split, **r))
    background_text = "\n".join(r["text"] for r in natural)

    # Twin pairs; codes must not occur in any natural passage.
    banned = {m.group(0) for m in re.finditer(r"\b[A-Z]{3}-\d{3}\b", background_text)}
    pairs, attempts = build_twins(toks, DESIGNS["main"]["pairs"], rng, banned)
    for p in pairs:
        for v in p["variants"]:
            assert v["code"] not in background_text

    with open(OUT / "twins.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    with open(OUT / "natural.jsonl", "w") as f:
        for r in natural:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    designs = {}
    for dname, d in DESIGNS.items():
        drng = random.Random(f"{SEED}/{dname}")
        dpairs = pairs[:d["pairs"]]
        order = list(range(len(dpairs)))
        drng.shuffle(order)
        per = len(dpairs) // len(d["exposures"])
        assignment = {}
        for k, idx in enumerate(order):
            p = dpairs[idx]
            exposed = drng.randrange(2)
            assignment[p["pair_id"]] = dict(exposure=d["exposures"][k // per], exposed_variant=exposed,
                                             exposed_record=p["variants"][exposed]["record_id"],
                                             withheld_record=p["variants"][1 - exposed]["record_id"])
        # detector development/test split: pairs kept together, stratified by exposure
        split = {}
        for e in d["exposures"]:
            ids = sorted(pid for pid, a in assignment.items() if a["exposure"] == e)
            drng.shuffle(ids)
            for k, pid in enumerate(ids):
                split[pid] = "dev" if k < len(ids) // 2 else "test"
        bg = [r["natural_id"] for r in natural if r["split"] == "member"][:d["background"]]
        presentations = [dict(kind="natural", id=i) for i in bg]
        for pid, a in assignment.items():
            presentations += [dict(kind="twin", id=a["exposed_record"], pair_id=pid)] * a["exposure"]
        drng.shuffle(presentations)
        for k, pr in enumerate(presentations):
            pr["index"] = k
        # length-matched natural evaluation subsets (by LLaDA token-length bins of 8)
        nat = {r["natural_id"]: r for r in natural}
        held = [r for r in natural if r["split"] == "heldout"]
        bins = defaultdict(list)
        for i in bg:
            bins[nat[i]["tokens"]["llada"] // 8].append(i)
        for b in bins.values():
            drng.shuffle(b)
        eval_members, eval_heldout = [], []
        for r in held:
            b = bins[r["tokens"]["llada"] // 8]
            if b:
                eval_members.append(b.pop())
                eval_heldout.append(r["natural_id"])
        n_steps = -(-len(presentations) // d["batch"])
        designs[dname] = dict(name=dname, **d, assignment=assignment, detector_split=split,
                              background_ids=bg, presentations=presentations, n_presentations=len(presentations),
                              optimizer_steps=n_steps, natural_eval=dict(members=eval_members, heldout=eval_heldout))
        (OUT / f"design_{dname}.json").write_text(json.dumps(designs[dname]))

    def h(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    code_tokens = {m: Counter(p["tokens"][m]["code_tokens"] for p in pairs) for m in toks}
    manifest = dict(
        version="v1", seed=SEED, wikitext=dict(revision=WIKI_REV, config="wikitext-103-raw-v1", split="train",
                                                articles=n_articles),
        tokenizer_revisions={m: resolve_revision(m) for m in toks}, window=WINDOW,
        rules=dict(natural=f"random {CANDIDATES} of the stripped non-heading train lines, 200-700 chars, exact/normalised dedupe, "
                           f"{MIN_TOKENS}-{MAX_CONTENT} content tokens under both tokenizers; held-out passages "
                           f"from articles disjoint from member articles (one per article)",
                   twins="templated fictional records; twins identical except the code; equal code token "
                         "count and identical non-code tokens under both tokenizers; code boundaries align "
                         "with token boundaries; codes unique and absent from natural passages"),
        counts=dict(pairs=len(pairs), twin_attempts=attempts, natural_members=len(members),
                    natural_heldout=len(heldout), candidate_passages=len(fit)),
        code_token_lengths={m: dict(sorted(c.items())) for m, c in code_tokens.items()},
        designs={k: dict(n_presentations=v["n_presentations"], optimizer_steps=v["optimizer_steps"],
                         batch=v["batch"], exposures=v["exposures"], pairs=v["pairs"],
                         natural_eval_pairs=len(v["natural_eval"]["members"])) for k, v in designs.items()},
        sha256={p.name: h(p) for p in sorted(OUT.glob("*.json*")) if p.name != "manifest.json"},
        script_sha256=h(Path(__file__)))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("counts", "code_token_lengths", "designs")}, indent=2))
    for p in pairs[:2]:
        for v in p["variants"]:
            print(v["code"], "|", v["text"])


if __name__ == "__main__":
    main()
