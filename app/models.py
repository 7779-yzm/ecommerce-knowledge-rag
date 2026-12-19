"""领域数据模型：文档、父块、子块、检索结果。"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class DocumentMeta:
    doc_id: str
    title: str
    category: str = "未分类"
    dept: str = ""
    version: str = "v1.0"
    effective_date: str = ""
    source: str = ""
    source_url: str = ""
    file_name: str = ""
    file_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParentBlock:
    parent_id: str
    doc_id: str
    doc_name: str
    page: int
    category: str
    version: str
    effective_date: str
    source_url: str
    heading: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChildChunk:
    chunk_id: str
    parent_id: str
    doc_id: str
    doc_name: str
    page: int
    category: str
    version: str
    effective_date: str
    source_url: str
    text: str
    position: int = 0
    tokens: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("tokens", None)
        return payload


@dataclass
class RetrievalHit:
    chunk: ChildChunk
    parent: ParentBlock
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0

    def to_payload(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "parent_id": self.parent.parent_id,
            "doc_id": self.chunk.doc_id,
            "doc_name": self.chunk.doc_name,
            "page": self.chunk.page,
            "category": self.chunk.category,
            "version": self.chunk.version,
            "effective_date": self.chunk.effective_date,
            "source_url": self.chunk.source_url,
            "text": self.chunk.text,
            "dense_score": round(self.dense_score, 4),
            "sparse_score": round(self.sparse_score, 4),
            "rrf_score": round(self.rrf_score, 4),
            "rerank_score": round(self.rerank_score, 4),
        }


@dataclass
class ParsedDocument:
    meta: DocumentMeta
    parents: list[ParentBlock] = field(default_factory=list)
    children: list[ChildChunk] = field(default_factory=list)


class JsonMixin:
    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)
