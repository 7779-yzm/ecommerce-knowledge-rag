"""评测命令行：python -m scripts.run_eval [--limit 20] [--no-baseline]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.context import AppContext  # noqa: E402
from app.eval.evaluator import Evaluator  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 120 条测试集评测")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条，0 表示全量")
    parser.add_argument("--no-baseline", action="store_true", help="跳过基线对照")
    args = parser.parse_args()

    context = AppContext()
    report = Evaluator(context).run(limit=args.limit, include_baseline=not args.no_baseline)
    summary = {key: value for key, value in report.items() if key not in ("details", "failures")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n未通过用例：")
    for item in report["failures"]:
        print(f"  {item['id']}  {item.get('detail', '')}  | {item['question']}")
    print(f"\n完整报告：{context.settings.eval_report_file}")


if __name__ == "__main__":
    main()
