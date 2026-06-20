from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from .config import CFG
from .indexing import tokenize
from .reranker import Reranker


@dataclass
class Hit:
    chunk_id: int
    score: float
    text: str
    url: str
    title: str
    web_id: int


def _rrf(rank_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranks in rank_lists:
        for r, doc in enumerate(ranks):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + r + 1)
    return scores


class HybridRetriever:
    def __init__(
        self,
        chunks: pd.DataFrame,
        index: faiss.Index,
        bm25: BM25Okapi,
        embedder: SentenceTransformer,
        reranker: Reranker | None = None,
    ) -> None:
        self.chunks = chunks.reset_index(drop=True)
        self.index = index
        self.bm25 = bm25
        self.embedder = embedder
        self.reranker = reranker

    def _dense(self, query: str, k: int) -> list[int]:
        q_vec = self.embedder.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        _, ids = self.index.search(q_vec, k)
        return [int(i) for i in ids[0] if i >= 0]

    def _sparse(self, query: str, k: int) -> list[int]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [int(i) for i in top]

    def _hit(self, chunk_idx: int, score: float) -> Hit:
        row = self.chunks.iloc[chunk_idx]
        return Hit(
            chunk_id=int(row["chunk_id"]),
            score=float(score),
            text=str(row["text"]),
            url=str(row["url"]),
            title=str(row["title"]),
            web_id=int(row["web_id"]),
        )

    def retrieve(self, query: str, top_k: int | None = None) -> list[Hit]:
        top_k = top_k or CFG.final_top_k
        dense_ids = self._dense(query, CFG.dense_top_k)
        sparse_ids = self._sparse(query, CFG.sparse_top_k)
        fused = _rrf([dense_ids, sparse_ids], k=CFG.rrf_k)
        candidates = [cid for cid, _ in sorted(fused.items(), key=lambda kv: -kv[1])]

        if self.reranker is None or len(candidates) <= top_k:
            return [self._hit(cid, fused[cid]) for cid in candidates[:top_k]]

        # Reranker делает уточнённую сортировку по cross-encoder скору
        pool = candidates[: CFG.rerank_top_k]
        passages = [str(self.chunks.iloc[cid]["text"]) for cid in pool]
        order = self.reranker.rerank(query, passages, top_k=top_k)
        return [self._hit(pool[i], 1.0 - rank / max(top_k, 1)) for rank, i in enumerate(order)]
