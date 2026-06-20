from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from collections import Counter
from typing import Sequence

from .config import CFG
from .indexing import tokenize
from .retrieval import Hit


SYSTEM_PROMPT = (
    "Ты — ассистент службы поддержки Альфа-Банка. "
    "Используй ТОЛЬКО информацию из предоставленного контекста с сайта alfabank.ru. "
    "Если ответа в контексте нет — кратко скажи, что нужно уточнить у оператора. "
    "Не выдумывай факты и не упоминай конкурентов. "
    "Отвечай по-русски, максимум 3-4 коротких предложения, в стиле клиентской поддержки. "
    "Не дублируй вопрос, не пиши «Спасибо за обращение»."
)


def _trim_context(hits: Sequence[Hit], budget_chars: int) -> str:
    parts: list[str] = []
    used = 0
    for i, h in enumerate(hits, 1):
        body = h.text.strip()
        piece = f"[{i}] {body}"
        if used + len(piece) > budget_chars and parts:
            break
        parts.append(piece)
        used += len(piece) + 2
    return "\n\n".join(parts)


def build_user_prompt(query: str, hits: Sequence[Hit]) -> str:
    context = _trim_context(hits, CFG.gen_context_chars_budget)
    return (
        f"Вопрос клиента: {query.strip()}\n\n"
        f"Контекст из базы знаний:\n{context}\n\n"
        "Сформулируй краткий полезный ответ строго по контексту. "
        "Если данных не хватает — попроси уточнить или направь к оператору."
    )


# ---------- Чистка/фильтрация фрагментов (для extractive fallback) ----------

_NAV_RX = re.compile(
    r"(\bблог\s+[🅰a-z0-9 \-‑–·|]*альфа|"
    r"полезные?\s+статьи|"
    r"\bменю\b|\bвойти\b|перейти в приложен|скачать прилож|"
    r"карта\s+сайта|выберите\s+регион|"
    r"\bинн[:\s]+\d|огрн[:\s]+\d|"
    r"\bсогласи[ея]\s+на\s+обработк|"
    r"cookie|подписк[аи]|оформить заявку|"
    r"альфа[‑\-]?банк\s+полезное|"
    r"информаци[яюие]\s+об\s+операторе)",
    re.IGNORECASE,
)
_BAD_CHAR_SET = set("→↓↑←|·•►▼▲▶◀»«§¶")
_MIN_LEN = 30
_MAX_LEN = 320
_STOPWORDS = {
    "и", "в", "во", "не", "на", "что", "с", "со", "как", "из", "к", "за",
    "у", "от", "до", "о", "об", "по", "при", "то", "ли", "же", "или",
    "если", "это", "этот", "эта", "эти", "тот", "та", "те",
    "а", "но", "был", "была", "было", "были",
}
_ADJACENT_DUP_RX = re.compile(r"(.{25,120}?)\s+\1")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "").replace("​", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _dedup_inside(text: str) -> str:
    if len(text) < 60:
        return text
    prev = None
    while prev != text:
        prev = text
        text = _ADJACENT_DUP_RX.sub(r"\1", text)
    return re.sub(r"\s{2,}", " ", text)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…])\s+(?=[А-ЯA-Z«\"\d])", text)
    out: list[str] = []
    for p in parts:
        p = p.strip(" \t·•—-|»«\"'")
        if not p:
            continue
        p = _dedup_inside(p)
        if p:
            out.append(p)
    return out


def _hash(text: str) -> str:
    norm = re.sub(r"[^\w]+", "", text.lower())
    return hashlib.md5(norm.encode("utf-8")).hexdigest()


def _is_garbage(sent: str) -> bool:
    if len(sent) < _MIN_LEN or len(sent) > _MAX_LEN * 1.5:
        return True
    if _NAV_RX.search(sent):
        return True
    if sum(1 for ch in sent if ch in _BAD_CHAR_SET) > 2:
        return True
    letters = [c for c in sent if c.isalpha()]
    if not letters:
        return True
    cyr = sum(1 for c in letters if "а" <= c.lower() <= "я" or c.lower() == "ё")
    if cyr / len(letters) < 0.45:
        return True
    if sum(1 for c in sent if c.isdigit()) / max(len(sent), 1) > 0.25:
        return True
    return False


def _score_sentence(sent: str, query_tokens: Counter[str]) -> float:
    if not query_tokens:
        return 0.0
    sent_tokens = Counter(t for t in tokenize(sent) if t not in _STOPWORDS and len(t) > 2)
    if not sent_tokens:
        return 0.0
    overlap = 0.0
    for tok, q_cnt in query_tokens.items():
        if tok in sent_tokens:
            overlap += min(q_cnt, sent_tokens[tok])
    norm = (len(sent) ** 0.5) / 6.0 + 1.0
    return overlap / norm


_FALLBACK = (
    "К сожалению, в базе знаний Альфа-Банка не нашлось точного ответа на ваш вопрос. "
    "Уточните, пожалуйста, формулировку или обратитесь к оператору в чате мобильного "
    "приложения либо по телефону 8 800 200-00-00."
)


def extractive_answer(
    hits: Sequence[Hit],
    query: str = "",
    max_chars: int | None = None,
    min_chars: int | None = None,
) -> str:
    """Извлекающий ответ: чистка → фильтр → ранжировка → дедуп → бюджет."""
    if not hits:
        return _FALLBACK
    max_chars = max_chars or CFG.answer_max_chars
    min_chars = min_chars or CFG.answer_min_chars

    q_tokens = Counter(t for t in tokenize(query) if t not in _STOPWORDS and len(t) > 2)
    scored: list[tuple[float, int, int, str]] = []
    seen_hashes: set[str] = set()

    for rank, h in enumerate(hits):
        text = _normalize(h.text)
        sents = _split_sentences(text)
        for idx, s in enumerate(sents):
            if _is_garbage(s):
                continue
            hh = _hash(s)
            if hh in seen_hashes:
                continue
            seen_hashes.add(hh)
            score = _score_sentence(s, q_tokens)
            position_bonus = 1.0 / (rank + 1) * 0.6 + 1.0 / (idx + 1) * 0.4
            scored.append((score + position_bonus, rank, idx, s))

    if not scored:
        text = _normalize(hits[0].text)
        return text[:max_chars] if text else _FALLBACK

    scored.sort(key=lambda x: (-x[0], x[1], x[2]))

    picked: list[tuple[int, int, str]] = []
    used = 0
    picked_tokens: set[str] = set()
    for _score, rank, idx, sent in scored:
        tokens = {t for t in tokenize(sent) if t not in _STOPWORDS and len(t) > 3}
        if tokens and picked_tokens:
            ov = len(tokens & picked_tokens) / max(len(tokens), 1)
            if ov > 0.7:
                continue
        if used + len(sent) + 1 > max_chars and used >= min_chars:
            break
        picked.append((rank, idx, sent))
        picked_tokens |= tokens
        used += len(sent) + 1
        if used >= max_chars:
            break

    if not picked:
        return _FALLBACK
    picked.sort(key=lambda x: (x[0], x[1]))
    answer = " ".join(p[2] for p in picked).strip()
    answer = re.sub(r"\s+([.,;:!?])", r"\1", answer)
    answer = re.sub(r"\s{2,}", " ", answer)
    return answer


# ---------- LLM генерация через llama-cpp (GGUF) ----------


class LlamaCppGenerator:
    """Локальная LLM через llama-cpp-python (квантизованный GGUF)."""

    def __init__(
        self,
        model_path: str | None = None,
        n_ctx: int | None = None,
        n_threads: int | None = None,
    ) -> None:
        from llama_cpp import Llama  # импорт здесь, чтобы импорт модуля не падал без llama_cpp

        path = str(model_path or CFG.llm_gguf_path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"GGUF model not found: {path}")
        threads = n_threads or max(2, (os.cpu_count() or 4) - 1)
        self.llm = Llama(
            model_path=path,
            n_ctx=n_ctx or CFG.llm_n_ctx,
            n_threads=threads,
            n_batch=512,
            verbose=False,
            chat_format="chatml",  # подходит для Qwen2.5
        )

    def _truncate_answer(self, text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        cut = text[:max_chars]
        # обрезаем по последнему окончанию предложения
        m = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        if m > max_chars * 0.5:
            return cut[: m + 1]
        return cut.rstrip() + "…"

    def generate(self, query: str, hits: Sequence[Hit]) -> str:
        user = build_user_prompt(query, hits)
        out = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            max_tokens=CFG.gen_max_new_tokens,
            temperature=0.2,
            top_p=0.9,
            repeat_penalty=1.1,
            stop=["\n\n\n"],
        )
        text = out["choices"][0]["message"]["content"].strip()
        # При генерации может прорезаться рассуждение — отрезаем «think»-блоки
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        text = _normalize(text)
        # Жёсткий контроль длины — критично для метрики L(q)
        return self._truncate_answer(text, max_chars=CFG.answer_max_chars + 80)


# Совместимость со старым кодом
LocalGenerator = LlamaCppGenerator
