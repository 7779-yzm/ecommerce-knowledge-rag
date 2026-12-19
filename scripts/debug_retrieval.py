"""检索调试：打印某条 query 的稠密 / BM25 / RRF / 精排各阶段结果，用于调参与排查。

用法：python scripts/debug_retrieval.py "七天无理由退货从哪天开始算"
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.context import AppContext  # noqa: E402

QUERIES = [
    "七天无理由退货从哪天开始算",
    "拆开包装还能不能七天无理由退货",
    "商家收到退货后多久必须退款",
    "生鲜商品坏了怎么赔付",
]


def main() -> None:
    ctx = AppContext()
    queries = sys.argv[1:] or QUERIES
    for query in queries:
        result = ctx.retriever.retrieve(query)
        print(f"\n=== {query}")
        print(f"tokens: {result.query_tokens}")
        for label, hits in (("RRF", result.fused[:6]), ("RERANK", result.reranked)):
            print(f"-- {label}")
            for hit in hits:
                print(
                    f"   {hit.rerank_score if label == 'RERANK' else hit.rrf_score:.4f} "
                    f"{hit.chunk.doc_id} {hit.parent.parent_id} p{hit.parent.page} "
                    f"dense={hit.dense_score:.3f} bm25={hit.sparse_score:.3f} "
                    f"| {hit.chunk.text[:40]}"
                )


if __name__ == "__main__":
    main()
