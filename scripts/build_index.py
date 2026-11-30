"""Build the dense (FAISS) and lexical (BM25) indexes over the label chunks.

Reads  data/processed/chunks.jsonl
Writes data/index/dense.faiss   - normalized bge embeddings, inner-product index
       data/index/bm25.pkl      - BM25 model over the same chunks
       data/index/chunks.jsonl  - chunk records in index order (row i = vector i)
       data/index/config.json   - model names / settings used to build

Run once on the GPU runtime; everything is saved, so later steps just load it.

Usage:
    python scripts/build_index.py
"""
from __future__ import annotations

import json
import pickle
import re
import shutil
import time
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# ----------------------------- config -----------------------------------------
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
# bge v1.5: passages are embedded as-is; queries get this instruction prefix.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 128
MAX_SEQ_LEN = 512
# -----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
INDEX = ROOT / "data" / "index"

STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or
that the this to was were will with not may can should if than then""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; keeps decimals like 2.5 and codes like cyp3a4."""
    toks = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [t for t in toks if t not in STOPWORDS]


def main() -> None:
    chunks = [json.loads(l) for l in CHUNKS.open()]
    texts = [c["embed_text"] for c in chunks]
    print(f"{len(chunks)} chunks from {len({c['drug'] for c in chunks})} drugs")
    INDEX.mkdir(parents=True, exist_ok=True)

    # ---- dense ----
    t0 = time.time()
    model = SentenceTransformer(EMBED_MODEL, device="cuda")
    model.max_seq_length = MAX_SEQ_LEN
    emb = model.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    # Exact search: a few thousand vectors don't need IVF/PQ approximation.
    index = faiss.IndexFlatIP(emb.shape[1])   # cosine, since vectors are normalized
    index.add(emb)
    faiss.write_index(index, str(INDEX / "dense.faiss"))
    print(f"dense: {index.ntotal} x {emb.shape[1]} in {time.time() - t0:.0f}s")

    # ---- lexical ----
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    with (INDEX / "bm25.pkl").open("wb") as f:
        pickle.dump(bm25, f)
    print("bm25: built")

    shutil.copy(CHUNKS, INDEX / "chunks.jsonl")
    (INDEX / "config.json").write_text(json.dumps({
        "embed_model": EMBED_MODEL, "query_prefix": QUERY_PREFIX,
        "max_seq_len": MAX_SEQ_LEN, "n_chunks": len(chunks), "dim": int(emb.shape[1]),
    }, indent=2))

    # ---- smoke test: does each retriever find sensible chunks? ----
    queries = [
        "What is the boxed warning for metformin?",
        "Can warfarin be taken with aspirin?",
        "maximum daily dose of gabapentin in renal impairment",
    ]
    for q in queries:
        qv = model.encode([QUERY_PREFIX + q], normalize_embeddings=True).astype(np.float32)
        _, d_ids = index.search(qv, 3)
        b_ids = np.argsort(bm25.get_scores(tokenize(q)))[::-1][:3]
        print(f"\nQ: {q}")
        for name, ids in (("dense", d_ids[0]), ("bm25 ", b_ids)):
            for i in ids:
                c = chunks[i]
                print(f"  {name} {c['drug']:14s} {c['section'][:30]:30s} | "
                      f"{(c['subsection'] or '')[:30]}")


if __name__ == "__main__":
    main()