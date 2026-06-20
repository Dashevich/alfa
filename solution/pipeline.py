from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import pandas as pd
from tqdm import tqdm

from .config import CFG
from .generation import LlamaCppGenerator, extractive_answer
from .indexing import build_bm25, build_dense_index, load_embedder, load_or_build_chunks
from .reranker import Reranker
from .retrieval import HybridRetriever


def build_pipeline(use_llm: bool = True, use_reranker: bool = True):
    chunks = load_or_build_chunks()
    embedder = load_embedder()
    dense = build_dense_index(chunks, embedder)
    bm25 = build_bm25(chunks)
    reranker = Reranker() if use_reranker else None
    retriever = HybridRetriever(chunks, dense, bm25, embedder, reranker=reranker)
    generator = LlamaCppGenerator() if use_llm else None
    return retriever, generator


def answer_one(retriever: HybridRetriever, generator: LlamaCppGenerator | None, query: str) -> str:
    hits = retriever.retrieve(query)
    if generator is None:
        return extractive_answer(hits, query=query)
    try:
        return generator.generate(query, hits)
    except Exception as exc:
        print(f"[warn] LLM failed: {exc}; fallback to extractive")
        return extractive_answer(hits, query=query)


def run(
    questions: Iterable[dict] | None = None,
    out_path: Path | None = None,
    use_llm: bool = True,
    use_reranker: bool = True,
    limit: int | None = None,
) -> Path:
    out_path = out_path or CFG.submission_csv
    if questions is None:
        df = pd.read_csv(CFG.questions_csv)
        if limit:
            df = df.head(limit)
        questions = df.to_dict("records")
    else:
        questions = list(questions)

    retriever, generator = build_pipeline(use_llm=use_llm, use_reranker=use_reranker)

    # Возобновление прогона — пропускаем уже обработанные q_id
    done: set = set()
    if out_path.exists() and out_path.stat().st_size > 0:
        try:
            existing = pd.read_csv(out_path)
            done = set(existing["q_id"].astype(int).tolist())
            print(f"[resume] {len(done)} answers already in {out_path.name}")
        except Exception:
            done = set()

    mode = "a" if done else "w"
    with open(out_path, mode, encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        if not done:
            writer.writerow(["q_id", "answer_new"])
        for q in tqdm(questions, desc="RAG"):
            qid = int(q["q_id"])
            if qid in done:
                continue
            ans = answer_one(retriever, generator, str(q["query"]))
            writer.writerow([qid, ans])
            f.flush()

    return out_path
