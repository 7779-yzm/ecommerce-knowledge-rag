"""向量化层：统一接口 + 两种真实实现。

- BGEM3Embedding：生产方案，调用 BAAI/bge-m3 输出 1024 维稠密向量（需 FlagEmbedding）；
- HashingEmbedding：无模型环境的确定性实现，TF-IDF 加权哈希投影，同一算法可复现，
  保证在没有 GPU / 无法下载模型时整条检索链路仍可运行、可评测。
"""
from __future__ import annotations

import hashlib
import logging
import math
from abc import ABC, abstractmethod
from typing import Iterable

import numpy as np

from ..config import Settings
from ..text import normalize, tokenize

logger = logging.getLogger(__name__)


class BaseEmbedding(ABC):
    name: str = "base"
    dim: int = 512

    @abstractmethod
    def encode_documents(self, texts: list[str], idf: dict[str, float]) -> np.ndarray:
        """返回 shape=(n, dim) 的 L2 归一化矩阵。"""

    @abstractmethod
    def encode_query(self, text: str, idf: dict[str, float]) -> np.ndarray:
        """返回 shape=(dim,) 的 L2 归一化向量。"""


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedding(BaseEmbedding):
    """TF-IDF 加权 + 符号哈希投影。

    每个 token 通过 md5 稳定映射到 [0, dim) 的某一维，符号由哈希位决定（减少碰撞抵消），
    权重为 (1 + log(tf)) * idf。虽然实现轻量，但与稀疏检索完全独立：
    向量路捕捉「词共现与权重」的语义相似，BM25 路捕捉精确词命中，两路互补关系成立。
    """

    def __init__(self, dim: int, lexicon: set[str] | None = None) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"
        self.lexicon = lexicon or set()

    @staticmethod
    def _slot(token: str) -> tuple[int, float]:
        digest = hashlib.md5(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little")
        sign = 1.0 if digest[4] & 1 else -1.0
        return index, sign

    def _encode_one(self, text: str, idf: dict[str, float]) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text, self.lexicon)
        if not tokens:
            return vector
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        for token, count in counts.items():
            index, sign = self._slot(token)
            weight = (1.0 + math.log(count)) * idf.get(token, 1.0)
            vector[index % self.dim] += sign * weight
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector

    def encode_documents(self, texts: list[str], idf: dict[str, float]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode_one(text, idf) for text in texts])

    def encode_query(self, text: str, idf: dict[str, float]) -> np.ndarray:
        return self._encode_one(normalize(text), idf)


class BGEM3Embedding(BaseEmbedding):
    """bge-m3 稠密向量；延迟加载模型，避免服务启动即占用显存。"""

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        self.name = "bge-m3"
        self.dim = 1024
        self.model_path = model_path
        self.device = device
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from FlagEmbedding import BGEM3FlagModel  # 延迟导入

            self._model = BGEM3FlagModel(self.model_path, use_fp16=self.device != "cpu", device=self.device)
        return self._model

    def _encode(self, texts: Iterable[str]) -> np.ndarray:
        model = self._ensure_model()
        output = model.encode(list(texts), batch_size=16, max_length=512, return_dense=True)
        return np.asarray(output["dense_vecs"], dtype=np.float32)

    def encode_documents(self, texts: list[str], idf: dict[str, float]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2_normalize(self._encode(texts))

    def encode_query(self, text: str, idf: dict[str, float]) -> np.ndarray:
        return _l2_normalize(self._encode([text]))[0]


def build_embedding(settings: Settings, lexicon: set[str] | None = None) -> BaseEmbedding:
    """按配置构建向量化器；模型缺失时退回哈希实现，并在日志中明确告警。"""
    backend = settings.embedding_backend.lower()
    if backend in {"bge-m3", "bge", "bgem3"}:
        try:
            return BGEM3Embedding(settings.bge_model_path, settings.bge_device)
        except Exception as exc:  # noqa: BLE001 - 记录原因后降级
            logger.warning("bge-m3 初始化失败（%s），回退到 hashing 向量化", exc)
    return HashingEmbedding(settings.embedding_dim, lexicon)
