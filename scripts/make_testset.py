"""Generate a synthetic question/answer test set from the label chunks.

Each answerable question is written by an LLM from ONE chunk, so we know which
drug + (sub)section holds the answer (used for retrieval hit@k / MRR).
Questions are spread over clinically important sections and across drugs.
A few unanswerable questions (drugs NOT in the corpus) test refusal.

Needs the judge LLM served with vLLM's OpenAI-compatible server, e.g.:
    vllm serve Qwen/Qwen2.5-32B-Instruct-AWQ --port 8000 \
        --max-model-len 8192 --gpu-memory-utilization 0.85

Writes data/eval/testset.csv. Review it by hand before evaluating:
    keep=0      -> question is dropped
    verified=1  -> you checked question + reference against the label
    edit question / reference text in place if they are slightly wrong

Usage:
    python scripts/make_testset.py
"""
from __future__ import annotations

import asyncio
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from openai import AsyncOpenAI

# ----------------------------- config -----------------------------------------
SERVER = "http://localhost:8000/v1"
GEN_MODEL = "Qwen/Qwen2.5-14B-Instruct-AWQ"
SEED = 0
N_ANSWERABLE = 140
OVERSAMPLE = 1.4          # generate extra, then filter bad ones
MIN_CHUNK_WORDS = 60      # skip tiny chunks: too little to ask about
CONCURRENCY = 32

# Share of answerable questions per label category (sums to 1).
CATEGORY_SHARE = {
    "boxed_warning": 0.08, "indications": 0.08, "dosage": 0.20,
    "contraindications": 0.10, "warnings": 0.18, "adverse_reactions": 0.08,
    "interactions": 0.16, "specific_populations": 0.08, "overdosage": 0.04,
}
# Section-title prefixes (PLR numbered and old format) for each category.
CATEGORY_PREFIXES = {
    "boxed_warning": ("BOXED WARNING",),
    "indications": ("1 ", "INDICATIONS"),
    "dosage": ("2 ", "DOSAGE AND", "DOSAGE &"),
    "contraindications": ("4 ", "CONTRAINDICATIONS"),
    "warnings": ("5 ", "WARNINGS", "PRECAUTIONS"),
    "adverse_reactions": ("6 ", "ADVERSE"),
    "interactions": ("7 ", "DRUG INTERACTIONS"),
    "specific_populations": ("8 ",),
    "overdosage": ("10 ", "OVERDOSAGE"),
}
STYLES = [
    "a direct factual question",
    "a short question phrased the way a patient might ask it",
    "a one-sentence clinical scenario question (e.g. a patient with a specific condition or co-medication)",
    "a yes/no question that also asks why",
]
# Common drugs; those NOT in the corpus become unanswerable questions.
OUT_OF_CORPUS = [
    "rivaroxaban", "dabigatran", "pantoprazole", "duloxetine", "venlafaxine",
    "lamotrigine", "topiramate", "sitagliptin", "tamsulosin", "finasteride",
    "sumatriptan", "propranolol", "spironolactone", "clonazepam", "zolpidem",
    "allopurinol", "colchicine", "hydroxychloroquine", "rosuvastatin", "cetirizine",
]
UNANSWERABLE_TEMPLATES = [
    "What is the recommended starting dose of {d} for adults?",
    "What are the contraindications for {d}?",
    "What serious warnings are listed for {d}?",
    "Which drugs should not be taken together with {d}?",
]
N_UNANSWERABLE = 15
# -----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "index" / "chunks.jsonl"
MANIFEST = ROOT / "data" / "raw" / "manifest.json"
OUT = ROOT / "data" / "eval" / "testset.csv"

PROMPT = """Drug label excerpt — {drug} | {path}:
\"\"\"{text}\"\"\"

Write ONE question that a clinician, pharmacist or patient might realistically ask, which this excerpt fully answers.
Rules:
- Name the drug "{drug}" explicitly in the question.
- It must be answerable from this excerpt alone; do not ask about anything the excerpt does not state.
- Prefer clinically useful facts: doses, thresholds, contraindications, interactions, warnings, monitoring.
- Never mention "the excerpt", "the label", "the passage" or section numbers.
- Style: {style}.

Return only JSON: {{"question": "...", "answer": "..."}}
The answer must be concise (1-3 sentences), complete, and keep the excerpt's exact numbers and units."""


def category_of(section: str) -> str | None:
    for cat, prefixes in CATEGORY_PREFIXES.items():
        if section.startswith(prefixes):
            return cat
    return None


def pick_chunks(chunks: list[dict], rng: random.Random) -> list[tuple[str, dict]]:
    """Sample chunks per category, spreading picks evenly across drugs."""
    by_cat = defaultdict(list)
    for c in chunks:
        cat = category_of(c["section"])
        if cat and len(c["text"].split()) >= MIN_CHUNK_WORDS:
            by_cat[cat].append(c)

    picks = []
    for cat, share in CATEGORY_SHARE.items():
        pool = by_cat.get(cat, [])
        rng.shuffle(pool)
        want = min(len(pool), round(N_ANSWERABLE * share * OVERSAMPLE))
        used = Counter()
        for _ in range(want):  # always take from the least-used drug
            best = min(pool, key=lambda c: used[c["drug"]])
            pool.remove(best)
            used[best["drug"]] += 1
            picks.append((cat, best))
    return picks


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d.get("question"), str) and isinstance(d.get("answer"), str) else None
    except json.JSONDecodeError:
        return None


async def generate(picks, client) -> list[dict]:
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(i, cat, c):
        path = c["section"] + (f" > {c['subsection']}" if c["subsection"] else "")
        prompt = PROMPT.format(drug=c["drug"], path=path, text=c["text"],
                               style=STYLES[i % len(STYLES)])
        async with sem:
            r = await client.chat.completions.create(
                model=GEN_MODEL, temperature=0.7, max_tokens=400,
                messages=[{"role": "user", "content": prompt}])
        qa = parse_json(r.choices[0].message.content or "")
        if qa is None:
            return None
        return {"type": "answerable", "category": cat, "drug": c["drug"],
                "question": qa["question"].strip(), "reference": qa["answer"].strip(),
                "source_chunk_id": c["chunk_id"], "source_section": c["section"],
                "source_subsection": c["subsection"] or "", "source_text": c["text"]}

    out = await asyncio.gather(*(one(i, cat, c) for i, (cat, c) in enumerate(picks)))
    return [o for o in out if o]


def keep_good(rows: list[dict], rng: random.Random) -> list[dict]:
    """Drop malformed questions, then trim each category to its quota."""
    seen, good = set(), defaultdict(list)
    for r in rows:
        q = r["question"]
        drug_word = r["drug"].split()[0].lower()
        if (drug_word not in q.lower() or not 6 <= len(q.split()) <= 60
                or not r["reference"] or q.lower() in seen
                or re.search(r"\b(excerpt|passage|the label)\b", q, re.I)):
            continue
        seen.add(q.lower())
        good[r["category"]].append(r)
    out = []
    for cat, share in CATEGORY_SHARE.items():
        out += good[cat][: round(N_ANSWERABLE * share)]
    rng.shuffle(out)
    return out


def unanswerable(manifest: dict, rng: random.Random) -> list[dict]:
    corpus = " ".join(f"{m['drug']} {m['title']}" for m in manifest.values()).lower()
    drugs = [d for d in OUT_OF_CORPUS if d not in corpus]
    rng.shuffle(drugs)
    rows = []
    for i, d in enumerate(drugs[:N_UNANSWERABLE]):
        rows.append({"type": "unanswerable", "category": "unanswerable", "drug": d,
                     "question": UNANSWERABLE_TEMPLATES[i % len(UNANSWERABLE_TEMPLATES)].format(d=d),
                     "reference": "Not in the corpus: the system should refuse.",
                     "source_chunk_id": "", "source_section": "", "source_subsection": "",
                     "source_text": ""})
    return rows


def main() -> None:
    rng = random.Random(SEED)
    chunks = [json.loads(l) for l in CHUNKS.open()]
    manifest = json.loads(MANIFEST.read_text())

    picks = pick_chunks(chunks, rng)
    print(f"generating from {len(picks)} chunks ...")
    client = AsyncOpenAI(base_url=SERVER, api_key="EMPTY")
    rows = keep_good(asyncio.run(generate(picks, client)), rng)
    rows += unanswerable(manifest, rng)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "keep", "verified", "type", "category", "drug", "question", "reference",
            "source_chunk_id", "source_section", "source_subsection", "source_text"]
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({"id": f"q{i:03d}", "keep": 1, "verified": 0, **r})

    print(f"{len(rows)} questions -> {OUT}")
    print(Counter(r["category"] for r in rows))


if __name__ == "__main__":
    main()