"""集中配置：全部来自环境变量，未配置时用安全默认值。"""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


class Settings:
    llm_base_url: str = os.getenv(
        "LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    llm_api_key: str = os.getenv("LLM_API_KEY", "").strip()
    chat_model: str = os.getenv("CHAT_MODEL", "qwen-plus")
    embed_model: str = os.getenv("EMBED_MODEL", "text-embedding-v4")

    # 没有 Key 或显式开启时走 Mock，保证链路可跑
    mock_mode: bool = os.getenv("MOCK_MODE", "1") == "1" or not llm_api_key

    chunk_size: int = _int("CHUNK_SIZE", 500)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 50)
    top_k: int = _int("TOP_K", 4)
    sim_threshold: float = _float("SIM_THRESHOLD", 0.60)
    mock_sim_threshold: float = _float("MOCK_SIM_THRESHOLD", 0.18)
    max_context_chars: int = _int("MAX_CONTEXT_CHARS", 2400)

    @property
    def effective_threshold(self) -> float:
        """Mock 向量是词面哈希，相似度值域远低于真实嵌入，单独一档阈值。"""
        return self.mock_sim_threshold if self.mock_mode else self.sim_threshold

    embed_dim: int = _int("EMBED_DIM", 1024)

    data_dir: Path = BASE_DIR / "data"
    raw_dir: Path = BASE_DIR / "data" / "raw"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    docs_meta_file: Path = BASE_DIR / "data" / "docs.json"

    def ensure_dirs(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
