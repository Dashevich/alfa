"""Cross-encoder reranker для повышения precision retrieval'а."""
from __future__ import annotations

import os

# Не хотим, чтобы при импорте HF лез в сеть — модели уже в кеше.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from sentence_transformers import CrossEncoder

from .config import CFG


class Reranker:
    """Лёгкий русскоязычный cross-encoder для переранжировки кандидатов."""

    def __init__(self, model_name: str | None = None, device: str = "cpu") -> None:
        self.model = CrossEncoder(model_name or CFG.reranker_model_name, device=device)

    @torch.no_grad()
    def rerank(self, query: str, passages: list[str], top_k: int) -> list[int]:
        """Возвращает индексы passages в порядке убывания релевантности (top-k)."""
        if not passages:
            return []
        pairs = [(query, p) for p in passages]
        scores = self.model.predict(pairs, show_progress_bar=False, batch_size=16)
        order = sorted(range(len(scores)), key=lambda i: -float(scores[i]))
        return order[:top_k]
