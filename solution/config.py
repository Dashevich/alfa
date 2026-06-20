from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT
CACHE_DIR = ROOT / "cache"
MODELS_DIR = ROOT / "models"
CACHE_DIR.mkdir(exist_ok=True)


@dataclass(frozen=True)
class Config:
    questions_csv: Path = DATA_DIR / "questions.csv"
    websites_csv: Path = DATA_DIR / "websites.csv"
    sample_csv: Path = DATA_DIR / "sample_submission (1).csv"
    submission_csv: Path = DATA_DIR / "submission.csv"

    chunks_pickle: Path = CACHE_DIR / "chunks_v2.pkl"
    embeddings_npy: Path = CACHE_DIR / "embeddings_v2.npy"
    faiss_index: Path = CACHE_DIR / "chunks_v2.faiss"
    bm25_pickle: Path = CACHE_DIR / "bm25_v2.pkl"

    embed_model_name: str = "intfloat/multilingual-e5-small"
    reranker_model_name: str = "DiTy/cross-encoder-russian-msmarco"
    llm_gguf_path: Path = MODELS_DIR / "qwen25-3b-q4km.gguf"

    # Меньшие чанки без overlap-обрывков
    chunk_target_chars: int = 450
    chunk_overlap_sentences: int = 1  # перекрытие по предложениям, не символам

    dense_top_k: int = 40
    sparse_top_k: int = 40
    rerank_top_k: int = 15
    final_top_k: int = 3
    rrf_k: int = 60

    embed_batch_size: int = 32

    # Для LLM-генерации: ~120 токенов ≈ 350 симв., в окне эталона
    gen_max_new_tokens: int = 160
    gen_context_chars_budget: int = 1800
    llm_n_ctx: int = 2048

    # Контроль длины extractive (медиана эталона 262, ставим 1.4x)
    answer_max_chars: int = 380
    answer_min_chars: int = 120


CFG = Config()
