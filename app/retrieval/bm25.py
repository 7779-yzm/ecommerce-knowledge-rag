"""BM25 稀疏检索：自行实现倒排索引，不依赖第三方检索库，便于审计与调参。"""
from __future__ import annotations

from collections import defaultdict

from ..models import ChildChunk
from ..text import tokenize


class BM25Index:
    def __init__(
        self,
        chunks: dict[str, ChildChunk],
        idf: dict[str, float],
        lexicon: set[str] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.idf = idf
        self.postings: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self.doc_len: dict[str, int] = {}
        for chunk_id, chunk in chunks.items():
            # 索引落盘时不会保存 token（体积考虑），加载后在此重建，保证 BM25 可用
            if not chunk.tokens:
                chunk.tokens = tokenize(f"{chunk.doc_name} {chunk.text}", lexicon)
            tokens = chunk.tokens
            self.doc_len[chunk_id] = len(tokens)
            counts: dict[str, int] = defaultdict(int)
            for token in tokens:
                counts[token] += 1
            for token, tf in counts.items():
                self.postings[token].append((chunk_id, tf))
        self.avg_len = (sum(self.doc_len.values()) / len(self.doc_len)) if self.doc_len else 0.0

    def search(self, tokens: list[str], top_k: int = 50) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        for token in set(tokens):
            postings = self.postings.get(token)
            if not postings:
                continue
            idf = self.idf.get(token, 1.0)
            for chunk_id, tf in postings:
                length = self.doc_len.get(chunk_id, 0)
                denominator = tf + self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1.0))
                scores[chunk_id] += idf * tf * (self.k1 + 1) / (denominator or 1.0)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    def debug_terms(self, tokens: list[str]) -> dict[str, int]:
        return {token: len(self.postings.get(token, [])) for token in set(tokens)}
