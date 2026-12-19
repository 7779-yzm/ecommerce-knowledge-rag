"""混合检索：稠密 + BM25 双路召回 → RRF 倒数排名融合 → 父块去重 → 精排 Top-K。"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ..config import Settings
from ..indexing.bundle import IndexBundle
from ..models import ChildChunk, ParentBlock, RetrievalHit
from ..retrieval.bm25 import BM25Index
from ..retrieval.embeddings import BaseEmbedding
from ..retrieval.rerank import BaseReranker
from ..store.vector_store import BaseVectorStore
from ..text import tokenize

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    query: str
    query_tokens: list[str] = field(default_factory=list)
    dense: list[RetrievalHit] = field(default_factory=list)
    sparse: list[RetrievalHit] = field(default_factory=list)
    fused: list[RetrievalHit] = field(default_factory=list)
    reranked: list[RetrievalHit] = field(default_factory=list)
    top1_score: float = 0.0
    mode: str = "hybrid"

    def to_trace(self) -> dict:
        return {
            "dense": [hit.to_payload() for hit in self.dense[:10]],
            "sparse": [hit.to_payload() for hit in self.sparse[:10]],
            "fused": [hit.to_payload() for hit in self.fused[:10]],
            "reranked": [hit.to_payload() for hit in self.reranked],
            "top1_score": round(self.top1_score, 4),
            "mode": self.mode,
        }


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        bundle: IndexBundle,
        embedding: BaseEmbedding,
        store: BaseVectorStore,
        reranker: BaseReranker,
        lexicon: set[str],
    ) -> None:
        self.settings = settings
        self.bundle = bundle
        self.embedding = embedding
        self.store = store
        self.reranker = reranker
        self.lexicon = lexicon
        self.bm25 = BM25Index(bundle.chunks, bundle.idf, lexicon)

    def refresh(self, bundle: IndexBundle) -> None:
        self.bundle = bundle
        self.bm25 = BM25Index(bundle.chunks, bundle.idf, self.lexicon)

    def _make_hit(self, chunk: ChildChunk, parent: ParentBlock | None) -> RetrievalHit | None:
        if parent is None:
            return None
        return RetrievalHit(chunk=chunk, parent=parent)

    def retrieve(self, query: str, top_k: int | None = None, dense_only: bool = False) -> RetrievalResult:
        settings = self.settings
        top_k = top_k or settings.rerank_top_k
        tokens = tokenize(query, self.lexicon)
        result = RetrievalResult(query=query, query_tokens=tokens, mode="dense_only" if dense_only else "hybrid")

        query_vector = self.embedding.encode_query(query, self.bundle.idf)
        dense_hits = self.store.search(query_vector, settings.dense_top_k)
        dense_map: dict[str, RetrievalHit] = {}
        for chunk_id, score in dense_hits:
            chunk = self.bundle.chunks.get(chunk_id)
            parent = self.bundle.parents.get(chunk.parent_id) if chunk else None
            hit = self._make_hit(chunk, parent) if chunk else None
            if hit is None:
                continue
            hit.dense_score = score
            dense_map[chunk_id] = hit
        result.dense = sorted(dense_map.values(), key=lambda item: item.dense_score, reverse=True)

        if dense_only:
            # 基线：仅稠密向量召回 Top-K 子块，不做 BM25 融合、不做父块扩展与精排
            seen_parents: set[str] = set()
            parents: list[RetrievalHit] = []
            for hit in result.dense[: settings.rerank_top_k]:
                if hit.parent.parent_id in seen_parents:
                    continue
                seen_parents.add(hit.parent.parent_id)
                hit.rerank_score = round(hit.dense_score, 4)
                parents.append(hit)
                if len(parents) >= top_k:
                    break
            result.fused = parents
            result.reranked = parents
            result.top1_score = parents[0].rerank_score if parents else 0.0
            return result

        sparse_hits = self.bm25.search(tokens, settings.sparse_top_k)
        for chunk_id, score in sparse_hits:
            hit = dense_map.get(chunk_id)
            if hit is None:
                chunk = self.bundle.chunks.get(chunk_id)
                parent = self.bundle.parents.get(chunk.parent_id) if chunk else None
                if chunk is None or parent is None:
                    continue
                hit = RetrievalHit(chunk=chunk, parent=parent)
                hit.dense_score = 0.0
            hit.sparse_score = score
            result.sparse.append(hit)
        result.sparse.sort(key=lambda item: item.sparse_score, reverse=True)

        # RRF：只看名次，规避向量分与 BM25 分量纲不一致的问题
        rrf_scores: dict[str, float] = {}
        for ranked in (result.dense, result.sparse):
            for rank, hit in enumerate(ranked, start=1):
                rrf_scores[hit.chunk.chunk_id] = rrf_scores.get(hit.chunk.chunk_id, 0.0) + 1.0 / (
                    settings.rrf_k + rank
                )

        fused_hits: list[RetrievalHit] = []
        for chunk_id, score in sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True):
            hit = dense_map.get(chunk_id)
            if hit is None:
                chunk = self.bundle.chunks.get(chunk_id)
                parent = self.bundle.parents.get(chunk.parent_id) if chunk else None
                if chunk is None or parent is None:
                    continue
                hit = RetrievalHit(chunk=chunk, parent=parent)
            hit.rrf_score = score
            fused_hits.append(hit)
        result.fused = fused_hits[: settings.dense_top_k]

        # 子块 → 父块：同一个父块只保留 RRF 最高的子块作为锚点
        parent_hits: dict[str, RetrievalHit] = {}
        for hit in result.fused:
            parent_id = hit.parent.parent_id
            current = parent_hits.get(parent_id)
            if current is None or hit.rrf_score > current.rrf_score:
                parent_hits[parent_id] = hit
        candidates = sorted(parent_hits.values(), key=lambda item: item.rrf_score, reverse=True)[:30]
        for hit in candidates:
            hit.dense_score = max(
                (child.dense_score for child in result.fused if child.parent.parent_id == hit.parent.parent_id),
                default=0.0,
            )

        result.reranked = self.reranker.rerank(query, candidates, tokens)[:top_k]
        result.top1_score = result.reranked[0].rerank_score if result.reranked else 0.0
        return result
