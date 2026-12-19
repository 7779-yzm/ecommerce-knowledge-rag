"""应用装配：读取配置 → 建/载索引 → 组装检索、路由、生成、评估依赖（单例）。"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .compliance.service import ComplianceService
from .config import Settings, settings as default_settings
from .generation.generator import AnswerGenerator
from .generation.llm import build_llm
from .indexing.bundle import IndexBundle
from .indexing.pipeline import BuildReport, IndexPipeline
from .params.repository import build_param_repository
from .params.service import ParamService
from .retrieval.embeddings import BaseEmbedding, build_embedding
from .retrieval.hybrid import HybridRetriever
from .retrieval.rerank import build_reranker
from .routing.agent import RouterAgent, SessionMemory, load_alias
from .store.vector_store import build_vector_store
from .tracing.repository import TraceRepository

logger = logging.getLogger(__name__)


def load_lexicon(settings: Settings) -> set[str]:
    path = settings.data_dir / "lexicon.json"
    if not path.exists():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    terms: set[str] = set()
    if isinstance(payload, dict):
        for value in payload.values():
            if isinstance(value, list):
                terms.update(str(item) for item in value)
    elif isinstance(payload, list):
        terms.update(str(item) for item in payload)
    return terms


class AppContext:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or default_settings
        self.settings.ensure_dirs()
        self.lexicon = load_lexicon(self.settings)
        self.embedding: BaseEmbedding = build_embedding(self.settings, self.lexicon)

        bundle = IndexBundle.load(self.settings.index_file, self.settings.storage_dir / "vectors.npz")
        if bundle is None:
            logger.info("未发现索引，开始首次建库")
            bundle, self.build_report = self._build_index(force=True)
        else:
            self.build_report = BuildReport([], [], [], [], bundle.doc_count, bundle.chunk_count, 0, bundle.version)
        self.bundle = bundle

        self.vector_store = build_vector_store(self.settings, self.bundle)
        self.reranker = build_reranker(self.settings, self.bundle.idf, self.lexicon)
        self.retriever = HybridRetriever(
            self.settings, self.bundle, self.embedding, self.vector_store, self.reranker, self.lexicon
        )

        self.llm = build_llm(self.settings)
        self.traces = TraceRepository(self.settings.sqlite_file)
        self.param_repo = build_param_repository(self.settings)
        self.sku_alias = load_alias(self.settings.data_dir / "sku_alias.json")
        self.param_alias = load_alias(self.settings.data_dir / "param_alias.json")
        self.router = RouterAgent(
            self.settings, self.llm, self.sku_alias, self.param_alias, SessionMemory(self.settings.max_history_turns)
        )
        self.param_service = ParamService(
            self.settings, self.param_repo, self.sku_alias, self.param_alias, self.llm
        )
        self.compliance = ComplianceService(self.settings, self.llm)
        self.generator = AnswerGenerator(self.settings, self.llm, self.lexicon, self.bundle.idf)

    def _build_index(self, force: bool = False) -> tuple[IndexBundle, BuildReport]:
        pipeline = IndexPipeline(self.settings, self.embedding, self.lexicon)
        return pipeline.build(force=force)

    def rebuild_index(self, force: bool = True) -> BuildReport:
        bundle, report = self._build_index(force=force)
        self.bundle = bundle
        self.vector_store.rebuild(bundle.chunks, bundle.vectors, bundle.vector_index)
        self.retriever.refresh(bundle)
        self.generator.idf = bundle.idf
        if hasattr(self.reranker, "idf"):
            self.reranker.idf = bundle.idf  # type: ignore[attr-defined]
        self.build_report = report
        logger.info("索引热更新完成：%s", report.to_dict())
        return report

    @property
    def asset_versions(self) -> dict:
        return {
            "index": self.bundle.version,
            "embedding": self.embedding.name,
            "rerank": self.reranker.name,
            "threshold": self.settings.score_threshold,
            "prompt": "doc-answer.v1",
            "blacklist": "compliance-rules.v1",
            "synonym": f"lexicon-{len(self.lexicon)}",
        }


_context: AppContext | None = None


def get_context() -> AppContext:
    global _context
    if _context is None:
        _context = AppContext()
    return _context
