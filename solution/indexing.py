from __future__ import annotations

import pickle
import re
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from .chunking import build_chunks
from .config import CFG


_TOKEN_RE = re.compile(r"[\w\-]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def load_or_build_chunks() -> pd.DataFrame:
    if CFG.chunks_pickle.exists():
        return pd.read_pickle(CFG.chunks_pickle)

    websites = pd.read_csv(CFG.websites_csv)
    chunks = build_chunks(websites)
    chunks.to_pickle(CFG.chunks_pickle)
    return chunks


def _passage_text(row: pd.Series) -> str:
    return f"passage: {row['text']}"


def build_dense_index(chunks: pd.DataFrame, embedder: SentenceTransformer) -> faiss.Index:
    if CFG.faiss_index.exists() and CFG.embeddings_npy.exists():
        return faiss.read_index(str(CFG.faiss_index))

    passages = [_passage_text(r) for _, r in chunks.iterrows()]
    embeddings = embedder.encode(
        passages,
        batch_size=CFG.embed_batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    np.save(CFG.embeddings_npy, embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(CFG.faiss_index))
    return index


def build_bm25(chunks: pd.DataFrame) -> BM25Okapi:
    if CFG.bm25_pickle.exists():
        with open(CFG.bm25_pickle, "rb") as f:
            return pickle.load(f)

    tokenized = [tokenize(t) for t in chunks["text"].tolist()]
    bm25 = BM25Okapi(tokenized)
    with open(CFG.bm25_pickle, "wb") as f:
        pickle.dump(bm25, f)
    return bm25


def load_embedder() -> SentenceTransformer:
    return SentenceTransformer(CFG.embed_model_name)
