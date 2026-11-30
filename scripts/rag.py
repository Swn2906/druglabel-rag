"""Retrieval + grounded answer generation over the DailyMed label index.

Three retrieval modes (compared in evaluation):
    dense          bge embeddings + FAISS, top-k
    hybrid         dense + BM25, fused with Reciprocal Rank Fusion (RRF)
    hybrid_rerank  hybrid candidates re-scored by a cross-encoder, top-k

Generation: Qwen2.5-7B-Instruct on vLLM, prompted to answer only from the
numbered sources and to cite them as [1], [2], ...

Usage:
    python scripts/rag.py                 # demo questions, all three modes
    # or from a notebook:
    import sys; sys.path.append("scripts")
    from rag import RAG
    rag = RAG()
    rag.answer("What is the boxed warning for metformin?")
"""
from __future__ import annotations

import json
import os
import pickle
from collections import defaultdict
from pathlib import Path

#os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import faiss
import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from build_index import tokenize  # same tokenizer BM25 was built with

# ----------------------------- config -----------------------------------------
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"   # A100/L4: "Qwen/Qwen2.5-7B-Instruct"
MODES = ("dense", "hybrid", "hybrid_rerank")

TOP_K = 5                 # chunks given to the LLM
K_DENSE = 20              # candidates from each retriever before fusion
K_BM25 = 20
RRF_K = 60                # standard RRF constant
RERANK_CANDIDATES = 30    # fused candidates re-scored by the cross-encoder
RERANK_BATCH = 8          # small batches: the reranker shares the GPU with vLLM
MAX_PER_SUBSECTION = 2    # stop overlapping chunks of one subsection filling all slots

GPU_MEM_FRACTION = 0.65   # vLLM's share of the GPU; rest for embedder/reranker (T4)
MAX_MODEL_LEN = 4096      # A100: 8192
MAX_NEW_TOKENS = 512
# -----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "data" / "index"

NOT_FOUND = "The provided label excerpts do not contain this information."
SYSTEM_PROMPT = f"""You answer questions about FDA drug labels using ONLY the numbered sources provided.
Rules:
- End every factual sentence with its citation, e.g. [1] or [2][3].
- If the sources do not contain the answer, reply exactly: "{NOT_FOUND}"
- Do not use outside knowledge. Keep doses, thresholds and warnings exactly as written.
- Be concise: 2-6 sentences or a short list."""


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank)."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def cite_label(c: dict) -> str:
    """Human-readable citation, e.g. 'metformin | 5 WARNINGS... > 5.1 ... (p. 4)'."""
    path = c["section"] + (f" > {c['subsection']}" if c["subsection"] else "")
    pages = (f"p. {c['page_start']}" if c["page_start"] == c["page_end"]
             else f"pp. {c['page_start']}-{c['page_end']}")
    return f"{c['drug']} | {path} ({pages})"


class RAG:
    def __init__(self, load_llm: bool = True):
        cfg = json.loads((INDEX / "config.json").read_text())
        self.chunks = [json.loads(l) for l in (INDEX / "chunks.jsonl").open()]
        self.index = faiss.read_index(str(INDEX / "dense.faiss"))
        with (INDEX / "bm25.pkl").open("rb") as f:
            self.bm25 = pickle.load(f)
        self.query_prefix = cfg["query_prefix"]

        self.llm = None
        if load_llm:  # load vLLM first so it sees the GPU memory it expects
            from vllm import LLM, SamplingParams
            self.llm = LLM(model=LLM_MODEL, gpu_memory_utilization=GPU_MEM_FRACTION,
                           max_model_len=MAX_MODEL_LEN)
            self.sampling = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)

        self.embedder = SentenceTransformer(cfg["embed_model"], device="cuda")
        # fp16 halves the reranker's memory (~1.1 GB instead of ~2.3 GB)
        self.reranker = CrossEncoder(RERANK_MODEL, device="cuda", max_length=512,
                                     model_kwargs={"torch_dtype": torch.float16})

    # ---------------- retrieval ----------------
    def dense(self, query: str, k: int) -> list[int]:
        qv = self.embedder.encode([self.query_prefix + query], normalize_embeddings=True,
                                  convert_to_numpy=True).astype(np.float32)
        _, ids = self.index.search(qv, k)
        return [int(i) for i in ids[0] if i >= 0]

    def lexical(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(scores)[::-1][:k]]

    def diversify(self, ranked: list[int], k: int = TOP_K) -> list[int]:
        """Keep rank order, but at most MAX_PER_SUBSECTION chunks per subsection."""
        seen: dict[tuple, int] = defaultdict(int)
        out = []
        for i in ranked:
            c = self.chunks[i]
            key = (c["drug"], c["section"], c["subsection"])
            if seen[key] < MAX_PER_SUBSECTION:
                seen[key] += 1
                out.append(i)
                if len(out) == k:
                    break
        return out

    def retrieve(self, query: str, mode: str = "hybrid_rerank") -> list[dict]:
        """Return TOP_K chunk records (with a 'score' field) for the query."""
        assert mode in MODES, mode
        if mode == "dense":
            ids = self.diversify(self.dense(query, K_DENSE))
            return [dict(self.chunks[i], score=None) for i in ids]

        fused = rrf([self.dense(query, K_DENSE), self.lexical(query, K_BM25)])
        if mode == "hybrid":
            return [dict(self.chunks[i], score=None) for i in self.diversify(fused)]

        cand = fused[:RERANK_CANDIDATES]
        scores = self.reranker.predict([(query, self.chunks[i]["embed_text"]) for i in cand],
                                       batch_size=RERANK_BATCH)
        order = np.argsort(scores)[::-1]
        score_of = {cand[j]: float(scores[j]) for j in order}
        ids = self.diversify([cand[j] for j in order])
        return [dict(self.chunks[i], score=score_of[i]) for i in ids]

    # ---------------- generation ----------------
    @staticmethod
    def build_messages(query: str, contexts: list[dict]) -> list[dict]:
        sources = "\n\n".join(f"[{n}] {cite_label(c)}\n{c['text']}"
                              for n, c in enumerate(contexts, start=1))
        user = f"Sources:\n{sources}\n\nQuestion: {query}"
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user}]

    def answer_batch(self, queries: list[str], mode: str = "hybrid_rerank") -> list[dict]:
        """Retrieve for each query, then generate all answers in one vLLM batch."""
        assert self.llm is not None, "RAG(load_llm=False) cannot generate"
        contexts = [self.retrieve(q, mode) for q in queries]
        convs = [self.build_messages(q, ctx) for q, ctx in zip(queries, contexts)]
        outs = self.llm.chat(convs, self.sampling, use_tqdm=len(queries) > 1)
        return [{"question": q, "mode": mode, "answer": o.outputs[0].text.strip(),
                 "contexts": ctx}
                for q, ctx, o in zip(queries, contexts, outs)]

    def answer(self, query: str, mode: str = "hybrid_rerank") -> dict:
        return self.answer_batch([query], mode)[0]


def show(result: dict) -> None:
    print(f"\n=== [{result['mode']}] {result['question']}")
    print(result["answer"])
    for n, c in enumerate(result["contexts"], start=1):
        print(f"  [{n}] {cite_label(c)}")


if __name__ == "__main__":
    rag = RAG()
    demo = [
        "What is the boxed warning for metformin?",
        "Can warfarin be taken with aspirin?",
        "What is the maximum daily dose of gabapentin for patients with creatinine clearance below 30 mL/min?",
        "Is sertraline safe to use with linezolid?",
        "What is the recommended dose of atorvastatin for treating migraines?",  # should refuse
    ]
    for mode in MODES:
        for r in rag.answer_batch(demo, mode):
            show(r)