# druglabel-rag — Grounded Q&A over FDA Drug Labels

> **Not medical advice.** This is a research/portfolio project. Answers come from FDA label text retrieved by an automated system and may be incomplete or wrong. Always consult a clinician or the official label.

A retrieval-augmented generation (RAG) pipeline that answers clinical questions about **42 prescription drugs** **only from their official FDA labels** (DailyMed), cites the exact drug › section › page, and refuses when the labels don't contain the answer. Retrieval strategies are compared with a reproducible evaluation (RAGAS + exact retrieval metrics).

## Results

42 FDA labels · 132 answerable + 13 unanswerable synthetic questions · generator Qwen2.5-7B-Instruct (AWQ) · judge Qwen2.5-14B-Instruct (AWQ) · single T4 GPU

| Retrieval | Faithfulness | Answer relevancy | Context precision | Context recall | Section hit@5 | Section MRR | False refusal ↓ |
|---|---|---|---|---|---|---|---|
| Dense (bge) | 0.928 | 0.894 | 0.934 | 0.992 | 0.932 | 0.797 | 0.023 |
| Hybrid (bge + BM25, RRF) | 0.936 | 0.888 | 0.939 | 0.996 | 0.924 | 0.748 | 0.015 |
| **Hybrid + cross-encoder rerank** | 0.933 | **0.902** | **0.956** | **1.000** | **0.977** | **0.812** | 0.030 |

**Takeaways**
- **Reranking improves retrieval.** The correct label subsection is in the top 5 for 97.7% of questions (vs 93.2% dense) and is ranked higher (MRR 0.797 → 0.812). The biggest gain is on **drug-interaction questions** (hit@5 0.82 → 1.00), which name two drugs; the cross-encoder matches both.
- **Hybrid alone ranks worse** (MRR 0.748): BM25 adds keyword matches from other labels. Fusion adds useful candidates, but the cross-encoder is what orders them.
- **Generation quality is stable across modes** (faithfulness ≈ 0.93) — expected, since the generator and prompt are fixed. The weakest categories are **adverse reactions, specific populations and dosage**, the most table-heavy label sections (see Limitations).
- Refusal accuracy on unanswerable questions is 11–12 of 13 depending on mode (a one-question difference — not significant).

Full per-question scores: [`results/v1_baseline/`](results/v1_baseline/).

## How it works

```mermaid
flowchart LR
    A[DailyMed API<br/>Rx label PDFs] --> B[Parse<br/>PyMuPDF + section detection]
    B --> C[Section-aware chunks<br/>drug · section · page]
    C --> D[(FAISS<br/>bge-base)]
    C --> E[(BM25)]
    Q[Question] --> D & E
    D & E --> F[Reciprocal Rank Fusion]
    F --> G[Cross-encoder rerank<br/>bge-reranker-v2-m3]
    G --> H[Top-5 chunks]
    H --> I[Qwen2.5-7B on vLLM<br/>cite or refuse]
    I --> J[Answer + citations]
```

1. **Data** (`scripts/download_labels.py`) — For each drug in `data/drugs.txt`, query the DailyMed v2 API for the most recent *Human Prescription Drug Label*, skip combination products, download the PDF. `data/raw/manifest.json` records set ID, version, date and source URL for every label (provenance for citations).
2. **Parsing & chunking** (`scripts/parse_chunk.py`) — PyMuPDF text extraction (the PDFs are digital, so no OCR). Running headers/footers are removed by frequency, the Highlights/TOC are skipped, and a rule-based state machine detects FDA PLR sections (`BOXED WARNING`, `5 WARNINGS AND PRECAUTIONS`, `5.1 …`) as well as older unnumbered headings. Chunks are ≤ 250 words with 40-word overlap and **never cross a subsection**. Each chunk is indexed with a context header (`metformin | 5 WARNINGS AND PRECAUTIONS > 5.1 Lactic Acidosis`) so it is findable even when its text never names the drug.
3. **Indexing** (`scripts/build_index.py`) — `BAAI/bge-base-en-v1.5` embeddings in a FAISS exact inner-product index (a few thousand vectors — approximate search would only cost recall), plus BM25 with a tokenizer that keeps doses (`2.5`) and enzyme codes (`cyp3a4`) intact.
4. **Retrieval & generation** (`scripts/rag.py`) — dense top-20 + BM25 top-20 → RRF → top-30 re-scored by `BAAI/bge-reranker-v2-m3` → top 5, at most 2 chunks per subsection. `Qwen2.5-7B-Instruct` on vLLM (temperature 0) answers **only from the numbered sources**, cites `[n]` after each claim, and replies *"The provided label excerpts do not contain this information."* otherwise.

## Evaluation

- **Test set** (`scripts/make_testset.py`) — A judge LLM writes one question + reference answer from each sampled chunk, stratified by clinical category (dosage, warnings, interactions, …) and spread across drugs. Because each question comes from a known subsection, retrieval can be scored **exactly**. 13 unanswerable questions (drugs not in the corpus) test refusal.
- **Generation & judging** (`scripts/evaluate.py`) — All questions are answered in each retrieval mode, then scored by a **separate, larger judge model** (Qwen2.5-14B) served with vLLM's OpenAI-compatible API:
  - *Faithfulness* — share of the answer's claims supported by the retrieved chunks (hallucination check).
  - *Answer relevancy* — whether the answer addresses the question.
  - *Context precision* — whether useful chunks are ranked first (average precision).
  - *Context recall* — share of the reference answer's claims found in the retrieved chunks.
  - *Section hit@5 / MRR* (no LLM) — whether, and how high, the source subsection was retrieved. Scored at subsection level so results stay comparable when chunking changes.
  - *Refusal accuracy / false-refusal rate* on unanswerable / answerable questions.
- Faithfulness and relevancy are averaged over answered questions; refusals are counted separately. Scores are cached per question, so runs resume after interruptions.

## Limitations

- **Synthetic, single-chunk questions.** Each question is written from one chunk and names the drug, which keeps context recall near 1.0. Paraphrased or multi-section questions would separate the retrieval modes more.
- **References are LLM-generated** and not yet hand-verified.
- **Judge and generator share a model family** (Qwen); a judge from another family would reduce shared blind spots.
- **Tables are flattened** into text, so dosing and adverse-reaction tables lose their row/column structure — the most likely cause of the lower scores in those categories.
- With n = 132, differences of about ±0.02 are within noise.

## Next steps

- Table-aware parsing (tables kept as markdown chunks) and an answer-correctness metric on hand-verified references — in progress.
- Hand-verify a subset of the test set; add paraphrased and multi-section questions.
- Gradio demo on Hugging Face Spaces.

## Run it

Requires a CUDA GPU (developed on a Colab T4, 16 GB).

```bash
pip install vllm                     # install first: may replace PyTorch, then restart
pip install -r requirements.txt

python scripts/download_labels.py    # PDFs + manifest
python scripts/parse_chunk.py        # section-aware chunks
python scripts/build_index.py        # FAISS + BM25
python scripts/rag.py                # demo questions in all three retrieval modes

# evaluation
vllm serve Qwen/Qwen2.5-14B-Instruct-AWQ --port 8000 \
    --max-model-len 6144 --gpu-memory-utilization 0.85 --enforce-eager &
python scripts/make_testset.py       # synthetic test set (judge server running)
pkill -f "vllm serve"                # free the GPU for the generator
python scripts/evaluate.py generate  # answers for all modes
# restart the judge server, then:
pip install ragas
python scripts/evaluate.py judge     # RAGAS + retrieval metrics -> results/
```

Settings live in a config block at the top of each script. On an A100, use the full-precision generator (`Qwen/Qwen2.5-7B-Instruct`) and a 32B judge.

## Repository layout

```
scripts/
  download_labels.py   DailyMed API -> PDFs + manifest
  parse_chunk.py       PDF -> section-aware chunks
  build_index.py       FAISS (bge) + BM25 indexes
  rag.py               retrieval modes + grounded generation
  make_testset.py      synthetic test set
  evaluate.py          generate / judge / report
data/
  drugs.txt            drug list
  raw/manifest.json    label provenance
  eval/testset.csv     questions, references, source sections
results/v1_baseline/   metrics table, summary, per-question scores
```

## Data & license

Drug labels come from [DailyMed](https://dailymed.nlm.nih.gov/) (U.S. National Library of Medicine); FDA labeling is in the public domain. PDFs and indexes are not committed — the scripts rebuild them.
