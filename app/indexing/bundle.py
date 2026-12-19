"""索引载体的持久化：index.json（元数据/块/IDF）+ vectors.npz（向量矩阵）。"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..models import ChildChunk, ParentBlock

logger = logging.getLogger(__name__)


@dataclass
class IndexBundle:
    version: str = ""
    encoder: str = ""
    dim: int = 0
    idf: dict[str, float] = field(default_factory=dict)
    chunks: dict[str, ChildChunk] = field(default_factory=dict)
    parents: dict[str, ParentBlock] = field(default_factory=dict)
    docs: dict[str, dict[str, Any]] = field(default_factory=dict)
    vectors: np.ndarray | None = None
    vector_index: dict[str, int] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.vectors is None:
            self.vectors = np.zeros((0, max(self.dim, 1)), dtype=np.float32)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def doc_count(self) -> int:
        return len(self.docs)

    def save(self, index_file: Path, vector_file: Path) -> None:
        payload = {
            "version": self.version,
            "encoder": self.encoder,
            "dim": int(self.vectors.shape[1]) if self.vectors is not None and self.vectors.size else self.dim,
            "idf": self.idf,
            "chunks": [chunk.to_dict() for chunk in self.chunks.values()],
            "parents": [parent.to_dict() for parent in self.parents.values()],
            "docs": self.docs,
            "vector_ids": list(self.vector_index.keys()),
            "stats": self.stats,
        }
        index_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        if self.vectors is not None and self.vectors.size:
            np.savez_compressed(vector_file, vectors=self.vectors.astype(np.float32))
        elif vector_file.exists():
            vector_file.unlink()
        logger.info("索引已保存：%s（%d 块）", index_file, self.chunk_count)

    @classmethod
    def load(cls, index_file: Path, vector_file: Path) -> "IndexBundle | None":
        if not index_file.exists():
            return None
        payload = json.loads(index_file.read_text(encoding="utf-8"))
        bundle = cls(
            version=payload.get("version", ""),
            encoder=payload.get("encoder", ""),
            dim=int(payload.get("dim", 0)),
            idf=payload.get("idf", {}),
            stats=payload.get("stats", {}),
        )
        bundle.chunks = {item["chunk_id"]: ChildChunk(**item) for item in payload.get("chunks", [])}
        bundle.parents = {item["parent_id"]: ParentBlock(**item) for item in payload.get("parents", [])}
        bundle.docs = payload.get("docs", {})
        vector_ids = payload.get("vector_ids", [])
        bundle.vector_index = {chunk_id: row for row, chunk_id in enumerate(vector_ids)}
        if vector_file.exists():
            with np.load(vector_file) as data:
                matrix = data["vectors"].astype(np.float32)
            if matrix.shape[0] == len(vector_ids):
                bundle.vectors = matrix
            else:
                logger.warning("向量矩阵与 chunk 数量不一致，需要重建索引")
                bundle.vectors = np.zeros((0, max(bundle.dim, 1)), dtype=np.float32)
        return bundle

    def vector_of(self, chunk_ids: list[str]) -> np.ndarray:
        rows = [self.vector_index[chunk_id] for chunk_id in chunk_ids if chunk_id in self.vector_index]
        if not rows or self.vectors is None:
            return np.zeros((0, max(self.dim, 1)), dtype=np.float32)
        return self.vectors[rows]
