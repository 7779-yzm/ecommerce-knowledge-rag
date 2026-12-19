"""索引结构检查：打印某文档的父块 / 子块，确认父子切片是否符合预期。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.context import AppContext  # noqa: E402


def main() -> None:
    ctx = AppContext()
    doc_id = sys.argv[1] if len(sys.argv) > 1 else "KB-001"
    print("parents:")
    for parent in ctx.bundle.parents.values():
        if parent.doc_id != doc_id:
            continue
        print(f"- {parent.parent_id} page={parent.page} heading={parent.heading!r} len={len(parent.text)}")
        print("   ", parent.text[:160].replace("\n", " "))
    print("children:")
    for chunk in ctx.bundle.chunks.values():
        if chunk.doc_id != doc_id:
            continue
        print(f"- {chunk.chunk_id} len={len(chunk.text)} :: {chunk.text[:60]}")


if __name__ == "__main__":
    main()
