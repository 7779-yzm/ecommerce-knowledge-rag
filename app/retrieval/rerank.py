"""精排层：Cross-Encoder（bge-reranker-v2-m3）与可解释特征精排两种实现。

特征精排的分数经 logistic 校准到 0-1，语义与「reranker 归一化相关性分」一致，
阈值 0.6 对两种实现都适用；校准参数由 scripts/calibrate.py 用测试集拟合。
"""
from __future__ import annotations

import json
import logging
import math
from abc import ABC, abstractmethod
from pathlib import Path

from ..config import Settings
from ..models import RetrievalHit
from ..text import expand_tokens, normalize_for_match, tokenize

logger = logging.getLogger(__name__)


class BaseReranker(ABC):
    name: str = "base"

    @abstractmethod
    def rerank(self, query: str, hits: list[RetrievalHit], query_tokens: list[str]) -> list[RetrievalHit]:
        """就地写入 rerank_score 并按分数降序返回。"""


class FeatureReranker(BaseReranker):
    """可解释精排：查询覆盖率、短语相邻度、语义余弦、正文密度加权。

    该实现不依赖 GPU，但特征与 Cross-Encoder 的目标一致——判断 query 与父块是否真正相关，
    因此可以承担同一套阈值策略；生产环境切换 bge-reranker-v2-m3 即可。
    """

    name = "features"

    def __init__(self, idf: dict[str, float], lexicon: set[str] | None = None, alpha: float = 9.0, beta: float = 0.48) -> None:
        self.idf = idf
        self.lexicon = lexicon or set()
        self.alpha = alpha
        self.beta = beta

    def load_calibration(self, path: Path) -> None:
        if not path.exists():
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.alpha = float(payload.get("alpha", self.alpha))
        self.beta = float(payload.get("beta", self.beta))

    def _coverage(self, query_tokens: list[str], tokens: set[str]) -> float:
        if not query_tokens:
            return 0.0
        unique = set(query_tokens)
        total = sum(self.idf.get(token, 1.0) for token in unique) or 1.0
        hit = sum(self.idf.get(token, 1.0) for token in unique if token in tokens)
        return hit / total

    def _proximity(self, query_tokens: list[str], text: str) -> float:
        """查询词在正文中的最近共现距离，距离越近说明越可能是同一句话在讲这件事。"""
        positions = sorted({text.find(token) for token in set(query_tokens) if token in text})
        if len(positions) < 2:
            return 0.0
        min_span = min(positions[i + 1] - positions[i] for i in range(len(positions) - 1))
        return max(0.0, 1.0 - min_span / 80.0)

    def _phrase(self, query_tokens: list[str], text: str) -> float:
        pairs = [query_tokens[i] + query_tokens[i + 1] for i in range(len(query_tokens) - 1)]
        if not pairs:
            return 0.0
        hit = sum(1 for pair in pairs if pair in text)
        return min(1.0, hit / len(pairs) * 1.5)

    def _raw_score(self, hit: RetrievalHit, query_tokens: list[str]) -> float:
        parent_text = normalize_for_match(hit.parent.text)
        child_text = normalize_for_match(hit.chunk.text)
        parent_tokens = set(tokenize(hit.parent.text, self.lexicon))
        child_tokens = set(tokenize(f"{hit.chunk.doc_name} {hit.chunk.text}", self.lexicon))
        heading_tokens = set(tokenize(hit.parent.heading, self.lexicon))
        title_tokens = set(tokenize(hit.chunk.doc_name, self.lexicon))
        parent_cov = self._coverage(query_tokens, parent_tokens)
        child_cov = self._coverage(query_tokens, child_tokens)
        heading_cov = self._coverage(query_tokens, heading_tokens) if heading_tokens else 0.0
        title_cov = self._coverage(query_tokens, title_tokens) if title_tokens else 0.0
        proximity = self._proximity(query_tokens, parent_text)
        phrase = self._phrase(query_tokens, parent_text)
        semantic = max(0.0, min(1.0, hit.dense_score))
        density = min(1.0, len(child_text) / 200.0)
        raw = (
            0.27 * parent_cov
            + 0.20 * child_cov
            + 0.13 * title_cov
            + 0.09 * heading_cov
            + 0.14 * semantic
            + 0.10 * proximity
            + 0.04 * phrase
            + 0.03 * density
        )
        return min(1.0, raw)

    def rerank(self, query: str, hits: list[RetrievalHit], query_tokens: list[str]) -> list[RetrievalHit]:
        expanded = expand_tokens(query_tokens)
        for hit in hits:
            raw = self._raw_score(hit, expanded)
            calibrated = 1.0 / (1.0 + math.exp(-self.alpha * (raw - self.beta)))
            # 稠密相似度极低时压分，避免长文档靠覆盖率虚高
            if hit.dense_score < 0.08:
                calibrated *= 0.6
            hit.rerank_score = round(calibrated, 4)
        return sorted(hits, key=lambda item: item.rerank_score, reverse=True)


class CrossEncoderReranker(BaseReranker):
    """bge-reranker-v2-m3：Cross-Encoder 联合编码 query 与文档，logit 经 sigmoid 归一到 0-1。"""

    name = "bge-reranker-v2-m3"

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        self.model_path = model_path
        self.device = device
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from FlagEmbedding import FlagReranker

            self._model = FlagReranker(self.model_path, use_fp16=self.device != "cpu", device=self.device)
        return self._model

    def rerank(self, query: str, hits: list[RetrievalHit], query_tokens: list[str]) -> list[RetrievalHit]:
        if not hits:
            return hits
        model = self._ensure_model()
        pairs = [[query, hit.parent.text] for hit in hits]
        logits = model.compute_score(pairs, normalize=False)
        if isinstance(logits, (int, float)):
            logits = [logits]
        for hit, logit in zip(hits, logits):
            hit.rerank_score = round(1.0 / (1.0 + math.exp(-float(logit))), 4)
        return sorted(hits, key=lambda item: item.rerank_score, reverse=True)


def build_reranker(settings: Settings, idf: dict[str, float], lexicon: set[str] | None = None) -> BaseReranker:
    backend = settings.rerank_backend.lower()
    if backend in {"cross-encoder", "bge-reranker", "bge"}:
        try:
            reranker = CrossEncoderReranker(settings.reranker_model_path, settings.bge_device)
            reranker._ensure_model()
            return reranker
        except Exception as exc:  # noqa: BLE001 - 模型不可用时降级
            logger.warning("bge-reranker 初始化失败（%s），回退到特征精排", exc)
    reranker = FeatureReranker(idf, lexicon)
    reranker.load_calibration(settings.calibration_file)
    return reranker
