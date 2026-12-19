"""冒烟测试：覆盖四路分流、阈值拒答、引用与参数库，用于交付前自检。

用法：python scripts/smoke_test.py [--rebuild]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.context import AppContext  # noqa: E402
from app.services.rag_service import RagService  # noqa: E402

QUESTIONS = [
    "你好，你能做什么",
    "iPhone 17 的屏幕尺寸和重量是多少",
    "小米14 的电池容量是多少毫安时",
    "这句话能不能用：全网最低价，包治百病",
    "这句话合规吗：这款面霜保湿效果不错，适合干性皮肤",
    "七天无理由退货从哪天开始算",
    "拆开包装还能不能七天无理由退货",
    "商家收到退货后多久必须退款",
    "生鲜商品坏了怎么赔付",
    "定金付了没付尾款能退吗",
    "虚假发货怎么赔付",
    "跨境保税商品支持七天无理由吗",
    "你们公司的仓库地址在哪里",
    "公司去年的营业收入是多少",
    "帮我查一下订单 20261101 现在到哪里了",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    ctx = AppContext()
    if args.rebuild:
        ctx.rebuild_index(force=True)
    service = RagService(ctx)

    for index, question in enumerate(QUESTIONS, start=1):
        response = service.chat(question, session_id=f"smoke-{index}")
        retrieval = response.retrieval
        top1 = f"{retrieval.top1_score:.3f}" if retrieval else "-"
        rejected = bool(retrieval and retrieval.rejected)
        print(f"\n[{index:02d}] {question}")
        print(f"     route={response.route.route}  top1={top1}  rejected={rejected}  {response.latency_ms}ms")
        print(f"     answer={response.answer.replace(chr(10), ' ')[:160]}")
        if response.citations:
            print(f"     citations={[f'{c.doc_name}#p{c.page}' for c in response.citations]}")


if __name__ == "__main__":
    main()
