"""向量库适配层：LocalVectorStore（进程内矩阵检索）与 MilvusVectorStore（生产向量库）。

两者实现同一接口，检索语义一致（COSINE / IP + 归一化向量），
通过 VECTOR_BACKEND 切换；Milvus 不可用时会在启动日志与 /api/system 中明确标注降级。
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np

from ..config import Settings
from ..indexing.bundle import IndexBundle
from ..models import ChildChunk

logger = logging.getLogger(__name__)


class BaseVectorStore(ABC):
    name: str = "base"

    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        """返回 [(chunk_id, similarity)]，similarity 为余弦相似度。"""

    @abstractmethod
    def rebuild(self, chunks: dict[str, ChildChunk], vectors: np.ndarray, vector_index: dict[str, int]) -> None:
        """全量重建索引（Milvus 走 drop/create，本地库直接替换矩阵）。"""


class LocalVectorStore(BaseVectorStore):
    """进程内向量检索：矩阵已 L2 归一化，点积即余弦相似度。"""

    name = "local"

    def __init__(self) -> None:
        self.vectors = np.zeros((0, 1), dtype=np.float32)
        self.chunk_ids: list[str] = []

    def rebuild(self, chunks: dict[str, ChildChunk], vectors: np.ndarray, vector_index: dict[str, int]) -> None:
        self.chunk_ids = list(vector_index.keys())
        self.vectors = vectors.astype(np.float32)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        if self.vectors.size == 0 or len(self.chunk_ids) == 0:
            return []
        query = query_vector.astype(np.float32).reshape(-1)
        if query.shape[0] != self.vectors.shape[1]:
            logger.warning("查询向量维度 %s 与索引维度 %s 不一致", query.shape[0], self.vectors.shape[1])
            return []
        similarities = self.vectors @ query
        top_k = min(top_k, similarities.shape[0])
        top_rows = np.argpartition(-similarities, top_k - 1)[:top_k]
        top_rows = top_rows[np.argsort(-similarities[top_rows])]
        return [(self.chunk_ids[row], float(similarities[row])) for row in top_rows]


class MilvusVectorStore(BaseVectorStore):
    """Milvus 实现：collection 内只存 chunk_id/doc_id/embedding，元数据仍由索引文件承载。"""

    name = "milvus"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.collection = settings.milvus_collection
        self.client = None
        self._connect()

    def _connect(self) -> None:
        try:
            from pymilvus import MilvusClient
        except ImportError as exc:  # pragma: no cover - 可选依赖
            raise RuntimeError("使用 Milvus 需要安装 pymilvus：pip install pymilvus") from exc
        self.client = MilvusClient(uri=self.settings.milvus_uri, timeout=5)
        self.client.list_collections()

    def rebuild(self, chunks: dict[str, ChildChunk], vectors: np.ndarray, vector_index: dict[str, int]) -> None:
        assert self.client is not None
        dim = int(vectors.shape[1]) if vectors.size else self.settings.embedding_dim
        if self.client.has_collection(self.collection):
            self.client.drop_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            dimension=dim,
            metric_type="COSINE",
            auto_id=False,
            primary_field_name="chunk_id",
            vector_field_name="embedding",
            id_type="string",
            max_length=128,
        )
        rows = []
        for chunk_id, row in vector_index.items():
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "vector": vectors[row].tolist(),
                    "doc_id": chunks[chunk_id].doc_id,
                }
            )
        if rows:
            self.client.insert(collection_name=self.collection, data=rows)
        logger.info("Milvus collection %s 重建完成，写入 %d 条", self.collection, len(rows))

    def delete_doc(self, doc_id: str) -> None:
        if self.client and self.client.has_collection(self.collection):
            self.client.delete(collection_name=self.collection, filter=f'doc_id == "{doc_id}"')

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        if self.client is None or not self.client.has_collection(self.collection):
            return []
        result = self.client.search(
            collection_name=self.collection,
            data=[query_vector.astype(np.float32).tolist()],
            limit=top_k,
            output_fields=["doc_id"],
        )
        hits: list[tuple[str, float]] = []
        for item in (result[0] if result else []):
            hits.append((str(item["id"]), float(item["distance"])))
        return hits


def build_vector_store(settings: Settings, bundle: IndexBundle) -> BaseVectorStore:
    """按配置构建向量库，并写入当前索引；失败时降级到本地检索。"""
    store: BaseVectorStore
    if settings.vector_backend.lower() == "milvus":
        try:
            store = MilvusVectorStore(settings)
        except Exception as exc:  # noqa: BLE001 - 连接失败降级
            logger.warning("Milvus 连接失败（%s），降级为本地向量检索", exc)
            store = LocalVectorStore()
    else:
        store = LocalVectorStore()
    store.rebuild(bundle.chunks, bundle.vectors, bundle.vector_index)
    return store
