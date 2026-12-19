"""离线建库链路：解析 → 父子切片 → 表格结构化 → 向量化 → 索引落盘，按文件 hash 增量更新。"""
from __future__ import annotations

import hashlib
import logging
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ..config import Settings
from ..models import ChildChunk, ParentBlock
from ..retrieval.embeddings import BaseEmbedding
from ..text import tokenize
from .bundle import IndexBundle
from .chunker import build_child_chunks, build_parent_blocks
from .parser import file_hash, parse_document

logger = logging.getLogger(__name__)
SUPPORTED = {".md", ".markdown", ".txt", ".pdf", ".docx"}
VECTOR_FILE_NAME = "vectors.npz"


@dataclass
class BuildReport:
    added: list[str]
    updated: list[str]
    deleted: list[str]
    unchanged: list[str]
    doc_count: int
    chunk_count: int
    reencoded: int
    version: str

    def to_dict(self) -> dict:
        return {
            "added": self.added,
            "updated": self.updated,
            "deleted": self.deleted,
            "unchanged_count": len(self.unchanged),
            "doc_count": self.doc_count,
            "chunk_count": self.chunk_count,
            "reencoded": self.reencoded,
            "version": self.version,
        }


class IndexPipeline:
    def __init__(self, settings: Settings, embedding: BaseEmbedding, lexicon: set[str]) -> None:
        self.settings = settings
        self.embedding = embedding
        self.lexicon = lexicon

    def _corpus_files(self) -> list[Path]:
        files = [
            path for path in sorted(self.settings.corpus_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in SUPPORTED and not path.name.startswith(".")
        ]
        return files

    def build(self, force: bool = False) -> tuple[IndexBundle, BuildReport]:
        settings = self.settings
        previous = IndexBundle.load(settings.index_file, settings.storage_dir / VECTOR_FILE_NAME)
        if previous is None:
            previous = IndexBundle(dim=self.embedding.dim)
        # force 只影响「是否复用切片与向量」，历史索引仍用于判断新增/更新/删除
        encoder_match = previous.encoder == self.embedding.name and previous.dim == self.embedding.dim

        files = self._corpus_files()
        file_hashes = {path.name: file_hash(path) for path in files}
        previous_docs: dict[str, dict] = previous.docs
        prev_by_file = {meta.get("file_name"): meta for meta in previous_docs.values()}

        added: list[str] = []
        updated: list[str] = []
        unchanged: list[str] = []
        new_chunks: dict[str, ChildChunk] = {}
        new_parents: dict[str, ParentBlock] = {}
        new_docs: dict[str, dict] = {}
        changed_doc_ids: set[str] = set()

        for path in files:
            digest = file_hashes[path.name]
            old = prev_by_file.get(path.name)
            is_unchanged = bool(old and old.get("file_hash") == digest and encoder_match and not force)
            if old is None:
                added.append(path.name)
            elif old.get("file_hash") != digest:
                updated.append(path.name)
            elif is_unchanged:
                unchanged.append(path.name)
            elif force:
                unchanged.append(path.name)  # 文件没变，仅强制重算切片与向量
            else:
                updated.append(path.name)

            if is_unchanged:
                doc_id = old["doc_id"]
                new_docs[doc_id] = old
                for chunk_id, chunk in previous.chunks.items():
                    if chunk.doc_id == doc_id:
                        new_chunks[chunk_id] = chunk
                for parent_id, parent in previous.parents.items():
                    if parent.doc_id == doc_id:
                        new_parents[parent_id] = parent
                continue

            try:
                parsed, blocks = parse_document(path, settings)
            except Exception as exc:  # noqa: BLE001 - 单文件失败不应中断整库
                logger.error("解析失败 %s：%s", path.name, exc)
                continue
            meta = parsed.meta
            changed_doc_ids.add(meta.doc_id)
            parents = build_parent_blocks(meta, blocks, settings)
            children = build_child_chunks(meta, parents, settings)
            for parent in parents:
                new_parents[parent.parent_id] = parent
            for chunk in children:
                new_chunks[chunk.chunk_id] = chunk
            new_docs[meta.doc_id] = {**meta.to_dict(), "block_count": len(blocks), "parent_count": len(parents)}

        deleted_doc_ids = [doc_id for doc_id in previous_docs if doc_id not in new_docs]
        deleted = [previous_docs[doc_id].get("file_name", doc_id) for doc_id in deleted_doc_ids]

        idf = self._compute_idf(list(new_chunks.values()))
        version_seed = hashlib.sha1(
            "|".join(f"{name}:{digest}" for name, digest in sorted(file_hashes.items())).encode("utf-8")
        ).hexdigest()[:8]
        version = f"{datetime.now():%Y%m%d}-{version_seed}"

        vectors, vector_index, reencoded = self._build_vectors(
            new_chunks, previous, encoder_match and not force, idf
        )

        bundle = IndexBundle(
            version=version,
            encoder=self.embedding.name,
            dim=self.embedding.dim,
            idf=idf,
            chunks=new_chunks,
            parents=new_parents,
            docs=new_docs,
            vectors=vectors,
            vector_index=vector_index,
            stats={
                "doc_count": len(new_docs),
                "chunk_count": len(new_chunks),
                "parent_count": len(new_parents),
                "built_at": datetime.now().isoformat(timespec="seconds"),
            },
        )
        bundle.save(settings.index_file, settings.storage_dir / VECTOR_FILE_NAME)

        report = BuildReport(
            added=added,
            updated=updated,
            deleted=deleted,
            unchanged=unchanged,
            doc_count=len(new_docs),
            chunk_count=len(new_chunks),
            reencoded=reencoded,
            version=version,
        )
        logger.info("建库完成：%s", report.to_dict())
        return bundle, report

    def _compute_idf(self, chunks: list[ChildChunk]) -> dict[str, float]:
        df: Counter[str] = Counter()
        for chunk in chunks:
            # 标题参与分词：让「七日无理由退货规则总则」这类标题词成为检索信号
            chunk.tokens = tokenize(f"{chunk.doc_name} {chunk.text}", self.lexicon)
            df.update(set(chunk.tokens))
        total = max(len(chunks), 1)
        return {token: math.log((total + 1) / (count + 1)) + 1.0 for token, count in df.items()}

    def _build_vectors(
        self,
        chunks: dict[str, ChildChunk],
        previous: IndexBundle,
        encoder_match: bool,
        idf: dict[str, float],
    ) -> tuple[np.ndarray, dict[str, int], int]:
        chunk_ids = list(chunks.keys())
        matrix = np.zeros((len(chunk_ids), self.embedding.dim), dtype=np.float32)
        to_encode_ids: list[str] = []
        reused = 0
        row_of = {chunk_id: row for row, chunk_id in enumerate(chunk_ids)}

        for row, chunk_id in enumerate(chunk_ids):
            if encoder_match and chunk_id in previous.vector_index:
                source_row = previous.vector_index[chunk_id]
                if previous.vectors is not None and source_row < previous.vectors.shape[0]:
                    matrix[row] = previous.vectors[source_row]
                    reused += 1
                    continue
            to_encode_ids.append(chunk_id)

        if to_encode_ids:
            texts = [f"{chunks[chunk_id].doc_name} {chunks[chunk_id].text}" for chunk_id in to_encode_ids]
            encoded = self.embedding.encode_documents(texts, idf)
            for position, chunk_id in enumerate(to_encode_ids):
                matrix[row_of[chunk_id]] = encoded[position]

        logger.info("向量化：复用 %d 条，新编码 %d 条", reused, len(to_encode_ids))
        return matrix, {chunk_id: row for row, chunk_id in enumerate(chunk_ids)}, len(to_encode_ids)


def build_index(settings: Settings, embedding: BaseEmbedding, lexicon: set[str], force: bool = False):
    pipeline = IndexPipeline(settings, embedding, lexicon)
    return pipeline.build(force=force)
