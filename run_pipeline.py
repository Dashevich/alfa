"""Точка входа для запуска RAG-pipeline.

Примеры:
    python run_pipeline.py                  # полный прогон с LLM
    python run_pipeline.py --no-llm         # без LLM (extractive ответы)
    python run_pipeline.py --limit 20       # быстрый smoke-тест на 20 вопросах
    python run_pipeline.py --out my.csv     # кастомный путь сабмита
"""
from __future__ import annotations

import argparse
from pathlib import Path

from solution.config import CFG
from solution.pipeline import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true", help="Использовать только извлекающие ответы")
    parser.add_argument("--limit", type=int, default=None, help="Ограничить число вопросов")
    parser.add_argument("--out", type=Path, default=CFG.submission_csv)
    args = parser.parse_args()

    out = run(use_llm=not args.no_llm, limit=args.limit, out_path=args.out)
    print(f"\nDone. Submission written to: {out}")


if __name__ == "__main__":
    main()
