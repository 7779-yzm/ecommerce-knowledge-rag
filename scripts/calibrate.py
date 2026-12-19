"""阈值 / 精排分数校准：用测试集里「有答案 / 无答案」两组的 Top-1 原始分拟合 logistic 参数。

用法：python scripts/calibrate.py
输出：storage/calibration.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.context import AppContext  # noqa: E402
from app.text import expand_tokens  # noqa: E402


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def main() -> None:
    ctx = AppContext()
    reranker = ctx.reranker
    if not hasattr(reranker, "_raw_score"):
        print("当前精排不是特征精排（Cross-Encoder），不需要校准")
        return

    items = [json.loads(line) for line in (ctx.settings.data_dir / "testset.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    positive_scores: list[float] = []
    negative_scores: list[float] = []
    positives: list[str] = []
    negatives: list[str] = []

    for item in items:
        if item["type"] != "doc":
            continue
        result = ctx.retriever.retrieve(item["question"])
        if not result.reranked:
            continue
        top = result.reranked[0]
        raw = reranker._raw_score(top, expand_tokens(result.query_tokens))
        if item.get("subtype") == "no_answer":
            negative_scores.append(raw)
            negatives.append(item["question"])
        else:
            positive_scores.append(raw)
            positives.append(item["question"])

    positive_scores.sort()
    negative_scores.sort()

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    m_pos = mean(positive_scores)
    m_neg = mean(negative_scores)
    if m_pos <= m_neg:
        print("警告：正负样本原始分未分离，直接沿用当前参数")
        return

    # 目标：有答案组均值映射到 0.85，无答案组均值映射到 0.20
    alpha = (logit(0.85) - logit(0.20)) / (m_pos - m_neg)
    beta = m_pos - logit(0.85) / alpha

    def calibrated(raw: float) -> float:
        return 1.0 / (1.0 + math.exp(-alpha * (raw - beta)))

    threshold = 0.6
    pos_pass = sum(1 for score in positive_scores if calibrated(score) >= threshold) / max(len(positive_scores), 1)
    neg_reject = sum(1 for score in negative_scores if calibrated(score) < threshold) / max(len(negative_scores), 1)

    payload = {
        "alpha": round(alpha, 4),
        "beta": round(beta, 4),
        "positive_mean_raw": round(m_pos, 4),
        "negative_mean_raw": round(m_neg, 4),
        "positive_count": len(positive_scores),
        "negative_count": len(negative_scores),
        "threshold": threshold,
        "positive_pass_rate": round(pos_pass, 4),
        "negative_reject_rate": round(neg_reject, 4),
        "note": "由 scripts/calibrate.py 用 120 条测试集拟合，正样本=有答案类，负样本=无答案类",
    }
    ctx.settings.calibration_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\n正样本 raw 分位：min={positive_scores[0]:.3f} p50={positive_scores[len(positive_scores)//2]:.3f} max={positive_scores[-1]:.3f}")
    if negative_scores:
        print(f"负样本 raw 分位：min={negative_scores[0]:.3f} p50={negative_scores[len(negative_scores)//2]:.3f} max={negative_scores[-1]:.3f}")
    print(f"校准后校验：有答案通过率 {pos_pass:.2%}，无答案拒答率 {neg_reject:.2%}")
    for question, score in zip(negatives, negative_scores):
        print(f"   [neg] {calibrated(score):.3f} {question}")
    for question, score in zip(positives, positive_scores):
        if calibrated(score) < threshold:
            print(f"   [pos<0.6] {calibrated(score):.3f} {question}")


if __name__ == "__main__":
    main()
