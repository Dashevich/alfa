"""Одноразовая сборка индексов (чанки, эмбеддинги, BM25) с кешем в cache/."""
from __future__ import annotations

import time

from solution.indexing import build_bm25, build_dense_index, load_embedder, load_or_build_chunks


def main() -> None:
    t0 = time.time()
    chunks = load_or_build_chunks()
    print(f"chunks: {len(chunks)} (in {time.time() - t0:.1f}s)")

    t0 = time.time()
    embedder = load_embedder()
    print(f"embedder loaded in {time.time() - t0:.1f}s")

    t0 = time.time()
    build_dense_index(chunks, embedder)
    print(f"dense index built in {time.time() - t0:.1f}s")

    t0 = time.time()
    build_bm25(chunks)
    print(f"bm25 built in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
