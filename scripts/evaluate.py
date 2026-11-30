"""Evaluate dense vs hybrid vs hybrid+rerank on the test set.

Two stages, run as separate processes (each needs most of the GPU):

  1) generate: answer every test question in all three modes with the RAG
     pipeline (Qwen-7B in-process). Saves data/eval/runs/<mode>.jsonl.
         python scripts/evaluate.py generate

  2) judge: score the saved answers with RAGAS, using a separate, larger judge
     LLM served by vLLM on :8000 (stop nothing else on the GPU first):
         vllm serve Qwen/Qwen2.5-14B-Instruct-AWQ --port 8000 \
             --max-model-len 6144 --gpu-memory-utilization 0.88
         python scripts/evaluate.py judge
     Scores are cached per question, so a Colab disconnect only loses the
     in-flight batch: re-run and it resumes.

Metrics
  RAGAS (answerable questions): faithfulness, answer_relevancy,
      context_precision (with reference), context_recall
  Retrieval (no LLM): section_hit@5, section_MRR - is a chunk from the
      drug + subsection the question was written from in the top 5?
  Refusal: refusal accuracy on unanswerable questions,
      false-refusal rate on answerable ones
Results: results/table.md, results/per_question.csv
"""
from __future__ import annotations

import asyncio
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

# ----------------------------- config -----------------------------------------
SERVER = "http://localhost:8000/v1"
JUDGE_MODEL = "Qwen/Qwen2.5-14B-Instruct-AWQ"   # A100: Qwen/Qwen2.5-32B-Instruct-AWQ
JUDGE_EMBED_MODEL = "BAAI/bge-base-en-v1.5"   # for answer_relevancy
CONCURRENCY = 8           # parallel metric calls against the judge server (T4)
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
GEN_METRICS = ("faithfulness", "answer_relevancy")   # averaged over non-refused answers
# -----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
TESTSET = ROOT / "data" / "eval" / "testset.csv"
RUNS = ROOT / "data" / "eval" / "runs"
RESULTS = ROOT / "results"
MODES = ("dense", "hybrid", "hybrid_rerank")   # same as rag.MODES


def load_testset() -> list[dict]:
    with TESTSET.open() as f:
        rows = [r for r in csv.DictReader(f) if r["keep"].strip() != "0"]
    print(f"{len(rows)} questions ({sum(r['verified'].strip() == '1' for r in rows)} verified)")
    return rows


def is_refusal(answer: str) -> bool:
    return "do not contain this information" in answer.lower()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open()] if path.exists() else []


# ============================ stage 1: generate ==============================
def generate() -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from rag import RAG, cite_label

    rows = load_testset()
    RUNS.mkdir(parents=True, exist_ok=True)
    ids = [r["id"] for r in rows]
    # Resume: skip modes already answered for exactly this question set.
    todo = [m for m in MODES
            if [x["id"] for x in read_jsonl(RUNS / f"{m}.jsonl")] != ids]
    print("already done:", [m for m in MODES if m not in todo] or "none")
    if not todo:
        return

    rag = RAG()
    for mode in todo:
        t0 = time.time()
        results = rag.answer_batch([r["question"] for r in rows], mode)
        with (RUNS / f"{mode}.jsonl").open("w") as f:
            for r, res in zip(rows, results):
                f.write(json.dumps({
                    "id": r["id"], "question": r["question"], "answer": res["answer"],
                    # exactly what the generator saw, header included
                    "contexts": [f"{cite_label(c)}\n{c['text']}" for c in res["contexts"]],
                    "context_keys": [[c["drug"], c["section"], c["subsection"] or ""]
                                     for c in res["contexts"]],
                }) + "\n")
        # Old judge scores belong to old answers.
        (RUNS / f"{mode}_scores.jsonl").unlink(missing_ok=True)
        print(f"{mode}: {len(rows)} answers in {time.time() - t0:.0f}s")


# ============================ stage 2: judge =================================
def wait_for_server(timeout_s: int = 1800) -> None:
    import requests
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            if requests.get(f"{SERVER}/models", timeout=5).ok:
                return
        except requests.RequestException:
            pass
        print("waiting for judge server ...")
        time.sleep(15)
    raise RuntimeError(f"no LLM server at {SERVER}")


def build_metrics():
    import instructor
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (AnswerRelevancy, ContextPrecisionWithReference,
                                           ContextRecall, Faithfulness)

    client = AsyncOpenAI(base_url=SERVER, api_key="EMPTY", timeout=600)
    # Mode.JSON uses response_format=json_object, which vLLM supports.
    # If you see JSON/validation errors, try instructor.Mode.MD_JSON.
    llm = llm_factory(JUDGE_MODEL, client=client, mode=instructor.Mode.JSON,
                      temperature=0.0, max_tokens=1024)
    emb = HuggingFaceEmbeddings(model=JUDGE_EMBED_MODEL, device="cpu")
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


def metric_inputs(name: str, run: dict, ref: str) -> dict:
    q, a, ctx = run["question"], run["answer"], run["contexts"]
    return {
        "faithfulness": dict(user_input=q, response=a, retrieved_contexts=ctx),
        "answer_relevancy": dict(user_input=q, response=a),
        "context_precision": dict(user_input=q, reference=ref, retrieved_contexts=ctx),
        "context_recall": dict(user_input=q, retrieved_contexts=ctx, reference=ref),
    }[name]


async def score_mode(mode: str, rows: dict, metrics: dict) -> None:
    runs = read_jsonl(RUNS / f"{mode}.jsonl")
    score_path = RUNS / f"{mode}_scores.jsonl"
    done = {(s["id"], s["metric"]) for s in read_jsonl(score_path)}

    jobs = []
    for run in runs:
        row = rows.get(run["id"])
        if row is None or row["type"] != "answerable":
            continue
        for name in METRICS:
            if (run["id"], name) not in done:
                jobs.append((run, name, row["reference"]))
    print(f"{mode}: {len(jobs)} metric calls to run ({len(done)} cached)")

    sem = asyncio.Semaphore(CONCURRENCY)
    lock = asyncio.Lock()
    n_done = 0

    async def one(run, name, ref):
        nonlocal n_done
        async with sem:
            try:
                res = await metrics[name].ascore(**metric_inputs(name, run, ref))
                value = float(res.value) if res.value is not None else float("nan")
            except Exception as e:  # one bad judge output shouldn't kill the run
                print(f"  [{mode}/{name}/{run['id']}] {type(e).__name__}: {str(e)[:120]}")
                value = float("nan")
        async with lock:
            with score_path.open("a") as f:
                f.write(json.dumps({"id": run["id"], "metric": name,
                                    "value": None if math.isnan(value) else value}) + "\n")
            n_done += 1
            if n_done % 50 == 0:
                print(f"  {mode}: {n_done}/{len(jobs)}")

    await asyncio.gather(*(one(*j) for j in jobs))


def mean(xs: list) -> float:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def retrieval_rank(row: dict, run: dict) -> int | None:
    """1-based rank of the first chunk from the source drug + (sub)section."""
    target = [row["drug"], row["source_section"], row["source_subsection"]]
    for rank, key in enumerate(run["context_keys"], start=1):
        if key == target:
            return rank
    return None


def report(rows: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    per_q, summary = [], {}
    for mode in MODES:
        runs = {r["id"]: r for r in read_jsonl(RUNS / f"{mode}.jsonl")}
        scores = {}
        for s in read_jsonl(RUNS / f"{mode}_scores.jsonl"):
            scores[(s["id"], s["metric"])] = s["value"]

        for qid, run in runs.items():
            row = rows.get(qid)
            if row is None:
                continue
            rank = retrieval_rank(row, run) if row["type"] == "answerable" else None
            rec = {"mode": mode, "id": qid, "type": row["type"],
                   "verified": row["verified"].strip() == "1", "category": row["category"],
                   "question": row["question"], "answer": run["answer"],
                   "refused": is_refusal(run["answer"]),
                   "section_rank": rank}
            for m in METRICS:
                rec[m] = scores.get((qid, m))
            per_q.append(rec)

        def agg(recs):
            ans = [r for r in recs if r["type"] == "answerable"]
            una = [r for r in recs if r["type"] == "unanswerable"]
            # A refusal has no claims, so RAGAS scores it ~0 for faithfulness and
            # relevancy. Score generation only on answered questions; refusals are
            # counted separately in false_refusal.
            answered = [r for r in ans if not r["refused"]]
            out = {m: mean([r[m] for r in (answered if m in GEN_METRICS else ans)])
                   for m in METRICS}
            out["section_hit@5"] = mean([float(r["section_rank"] is not None) for r in ans])
            out["section_MRR"] = mean([1 / r["section_rank"] if r["section_rank"] else 0.0
                                       for r in ans])
            out["false_refusal"] = mean([float(r["refused"]) for r in ans])
            out["refusal_acc"] = mean([float(r["refused"]) for r in una])
            out["n"] = len(ans)
            return out

        recs = [r for r in per_q if r["mode"] == mode]
        summary[mode] = {"all": agg(recs), "verified": agg([r for r in recs if r["verified"]])}

    with (RESULTS / "per_question.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_q[0].keys()))
        w.writeheader()
        w.writerows(per_q)

    cols = list(METRICS) + ["section_hit@5", "section_MRR", "false_refusal", "refusal_acc"]
    lines = []
    for subset in ("verified", "all"):
        n = summary[MODES[0]][subset]["n"]
        lines += [f"\n### {subset} questions (n={n} answerable)\n",
                  "| mode | " + " | ".join(cols) + " |",
                  "|---|" + "---|" * len(cols)]
        for mode in MODES:
            s = summary[mode][subset]
            lines.append(f"| {mode} | " + " | ".join(
                "–" if math.isnan(s[c]) else f"{s[c]:.3f}" for c in cols) + " |")
    table = "\n".join(lines)
    (RESULTS / "table.md").write_text(
        f"Judge: {JUDGE_MODEL}  |  generator: see scripts/rag.py\n{table}\n")
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(table)


def judge() -> None:
    rows = {r["id"]: r for r in load_testset()}
    wait_for_server()
    metrics = build_metrics()
    for mode in MODES:
        asyncio.run(score_mode(mode, rows, metrics))
    report(rows)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "generate":
        generate()
    elif stage == "judge":
        judge()
    elif stage == "report":   # re-print the table from cached scores
        report({r["id"]: r for r in load_testset()})
    else:
        sys.exit("usage: python scripts/evaluate.py [generate|judge|report]")