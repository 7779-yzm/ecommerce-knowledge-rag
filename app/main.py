"""启动入口：python -m app.main --port 8010"""
from __future__ import annotations

import argparse
import logging
import threading
import webbrowser

import uvicorn

from .api import create_app
from .config import settings


def main() -> None:
    parser = argparse.ArgumentParser(description="E-CommRAG 电商企业知识库问答系统")
    parser.add_argument("--host", default=settings.host)
    parser.add_argument("--port", type=int, default=settings.port)
    parser.add_argument("--reload", action="store_true", help="开发模式热重载")
    parser.add_argument("--rebuild", action="store_true", help="启动前强制重建索引")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    app = create_app()
    if args.rebuild:
        report = app.state.context.rebuild_index(force=True)
        logging.getLogger(__name__).info("索引重建完成：%s", report.to_dict())

    if not args.no_browser:
        url = f"http://{args.host}:{args.port}/"
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
