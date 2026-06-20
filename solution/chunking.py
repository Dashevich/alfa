from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import pandas as pd

from .config import CFG


_WS_RE = re.compile(r"[ \t ]+")
_NL_RE = re.compile(r"\n{3,}")
_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[А-ЯA-Z«\"\d])")

_HARD_NAV = re.compile(
    r"(копирайт|©\s*\d{4}|cookie|подписк[аи]|"
    r"\bменю\b|войти|карта\s+сайта|выберите\s+регион|"
    r"перейти в приложен|скачать прилож|"
    r"альфа[‑\-]?банк\s+полезное|"
    r"полезные?\s+статьи)",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("­", "").replace("​", "")
    text = _WS_RE.sub(" ", text)
    text = _NL_RE.sub("\n\n", text)
    return text.strip()


def _split_paragraphs(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return parts or ([text] if text else [])


def _split_to_sentences(paragraph: str) -> list[str]:
    """Сначала режем абзац на «строки» (для маркированных списков),
    затем каждую строку — на предложения."""
    lines = [l.strip(" \t·•—-|") for l in paragraph.split("\n") if l.strip()]
    out: list[str] = []
    for line in lines:
        if len(line) < 500:
            out.append(line)
            continue
        for s in _SENT_SPLIT.split(line):
            s = s.strip()
            if s:
                out.append(s)
    return out


def _is_navlike(text: str) -> bool:
    """Чанк состоит в основном из навигационных подписей."""
    if not text:
        return True
    if _HARD_NAV.search(text):
        # есть навигация — но если в чанке есть и нормальный текст, оставим
        if len(text) < 200:
            return True
    # Кириллица < 30% — таблица тарифов/HTML мусор
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    cyr = sum(1 for c in letters if "а" <= c.lower() <= "я" or c.lower() == "ё")
    if cyr / len(letters) < 0.3:
        return True
    # Спецсимволы навигации
    nav_chars = sum(1 for c in text if c in "→↓↑←|·•►▼▲▶◀")
    if nav_chars > 8:
        return True
    return False


def _pack_sentences(
    sentences: list[str],
    target: int,
    overlap_sents: int,
) -> list[str]:
    """Группирует предложения в чанки около target символов с overlap по предложениям."""
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    def flush_buf() -> None:
        nonlocal buf, buf_len
        if buf:
            chunks.append(" ".join(buf).strip())

    for s in sentences:
        if not s:
            continue
        if buf_len + len(s) + 1 > target and buf:
            flush_buf()
            # перекрытие: оставляем последние overlap_sents предложений
            if overlap_sents > 0:
                buf = buf[-overlap_sents:]
                buf_len = sum(len(x) + 1 for x in buf)
            else:
                buf = []
                buf_len = 0
        buf.append(s)
        buf_len += len(s) + 1

        # Если одно предложение само переполняет target — режем по словам
        if buf_len > target * 2:
            joined = " ".join(buf)
            words = joined.split()
            cur: list[str] = []
            cur_len = 0
            buf = []
            buf_len = 0
            for w in words:
                if cur_len + len(w) + 1 > target and cur:
                    chunks.append(" ".join(cur))
                    cur = []
                    cur_len = 0
                cur.append(w)
                cur_len += len(w) + 1
            if cur:
                chunks.append(" ".join(cur))

    flush_buf()
    return [c for c in chunks if c]


@dataclass
class Chunk:
    chunk_id: int
    web_id: int
    url: str
    title: str
    text: str


def build_chunks(websites: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    chunk_id = 0
    for _, row in websites.iterrows():
        title = normalize_text(row.get("title", "") or "")
        text = normalize_text(row.get("text", "") or "")
        if not text:
            continue
        # Собираем все предложения корпуса
        sentences: list[str] = []
        for para in _split_paragraphs(text):
            sentences.extend(_split_to_sentences(para))
        # Фильтруем явный мусор на уровне предложений
        sentences = [s for s in sentences if len(s) >= 12]
        if not sentences:
            continue

        for ch in _pack_sentences(
            sentences,
            target=CFG.chunk_target_chars,
            overlap_sents=CFG.chunk_overlap_sentences,
        ):
            if _is_navlike(ch):
                continue
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "web_id": int(row["web_id"]),
                    "url": row.get("url", ""),
                    "title": title,
                    "text": ch,
                }
            )
            chunk_id += 1

    return pd.DataFrame(rows)
