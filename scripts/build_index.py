"""离线建库命令行：python -m scripts.build_index --force"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.context import AppContext  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 / 增量更新知识库索引")
    parser.add_argument("--force", action="store_true", help="忽略文件 hash，全量重建")
    args = parser.parse_args()

    context = AppContext()
    report = context.rebuild_index(force=args.force)
    payload = report.to_dict()
    print("索引版本：", payload["version"])
    print("文档数：", payload["doc_count"], " 子块数：", payload["chunk_count"])
    print("新增：", payload["added"] or "无")
    print("更新：", payload["updated"] or "无")
    print("删除：", payload["deleted"] or "无")
    print("复用未变更文档：", payload["unchanged_count"], " 新编码向量：", payload["reencoded"])


if __name__ == "__main__":
    main()
