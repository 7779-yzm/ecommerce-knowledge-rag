"""全局配置：所有可切换后端与检索参数集中在此，支持 .env / 环境变量覆盖。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """极简 .env 解析，避免为读取几个配置引入额外依赖。"""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


ROOT = Path(__file__).resolve().parent.parent
_load_dotenv(ROOT / ".env")


@dataclass
class Settings:
    # ---------- 路径 ----------
    root: Path = ROOT
    data_dir: Path = ROOT / "data"
    corpus_dir: Path = ROOT / "data" / "corpus"
    storage_dir: Path = ROOT / "storage"
    web_dir: Path = ROOT / "web"

    # ---------- 服务 ----------
    host: str = field(default_factory=lambda: _env("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("PORT", 8010))

    # ---------- 生成模型（OpenAI 兼容协议，可对接 DashScope/Qwen、vLLM、Ollama） ----------
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "auto"))
    llm_base_url: str = field(
        default_factory=lambda: _env("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    )
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen-plus"))
    llm_timeout: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT", 40.0))
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.1))

    # ---------- 向量化 ----------
    # bge-m3：需要 pip install FlagEmbedding；hashing：无需模型，确定性 TF-IDF 哈希投影
    embedding_backend: str = field(default_factory=lambda: _env("EMBEDDING_BACKEND", "hashing"))
    embedding_dim: int = field(default_factory=lambda: _env_int("EMBEDDING_DIM", 512))
    bge_model_path: str = field(default_factory=lambda: _env("BGE_MODEL_PATH", "BAAI/bge-m3"))
    bge_device: str = field(default_factory=lambda: _env("BGE_DEVICE", "cpu"))

    # ---------- 精排 ----------
    # cross-encoder：bge-reranker-v2-m3；features：基于查询覆盖度/紧邻度/语义余弦的特征精排
    rerank_backend: str = field(default_factory=lambda: _env("RERANK_BACKEND", "features"))
    reranker_model_path: str = field(
        default_factory=lambda: _env("RERANKER_MODEL_PATH", "BAAI/bge-reranker-v2-m3")
    )

    # ---------- 向量库 ----------
    vector_backend: str = field(default_factory=lambda: _env("VECTOR_BACKEND", "local"))
    milvus_uri: str = field(default_factory=lambda: _env("MILVUS_URI", "http://127.0.0.1:19530"))
    milvus_collection: str = field(default_factory=lambda: _env("MILVUS_COLLECTION", "ecomm_rag_chunks"))

    # ---------- 参数库 ----------
    db_backend: str = field(default_factory=lambda: _env("DB_BACKEND", "sqlite"))
    mysql_host: str = field(default_factory=lambda: _env("MYSQL_HOST", "127.0.0.1"))
    mysql_port: int = field(default_factory=lambda: _env_int("MYSQL_PORT", 3306))
    mysql_user: str = field(default_factory=lambda: _env("MYSQL_USER", "root"))
    mysql_password: str = field(default_factory=lambda: _env("MYSQL_PASSWORD", ""))
    mysql_database: str = field(default_factory=lambda: _env("MYSQL_DATABASE", "ecomm_rag"))

    # ---------- 检索链路参数 ----------
    dense_top_k: int = field(default_factory=lambda: _env_int("DENSE_TOP_K", 50))
    sparse_top_k: int = field(default_factory=lambda: _env_int("SPARSE_TOP_K", 50))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    rerank_top_k: int = field(default_factory=lambda: _env_int("RERANK_TOP_K", 5))
    score_threshold: float = field(default_factory=lambda: _env_float("SCORE_THRESHOLD", 0.6))
    parent_size: int = field(default_factory=lambda: _env_int("PARENT_SIZE", 600))
    child_size: int = field(default_factory=lambda: _env_int("CHILD_SIZE", 200))
    child_overlap: int = field(default_factory=lambda: _env_int("CHILD_OVERLAP", 50))
    page_chars: int = field(default_factory=lambda: _env_int("PAGE_CHARS", 900))

    # ---------- 其他 ----------
    max_history_turns: int = field(default_factory=lambda: _env_int("MAX_HISTORY_TURNS", 6))

    def ensure_dirs(self) -> None:
        for path in (self.storage_dir, self.corpus_dir):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def index_file(self) -> Path:
        return self.storage_dir / "index.json"

    @property
    def manifest_file(self) -> Path:
        return self.storage_dir / "manifest.json"

    @property
    def sqlite_file(self) -> Path:
        return self.storage_dir / "ecomm_rag.db"

    @property
    def eval_report_file(self) -> Path:
        return self.storage_dir / "eval_report.json"

    @property
    def calibration_file(self) -> Path:
        return self.storage_dir / "calibration.json"


settings = Settings()
settings.ensure_dirs()
