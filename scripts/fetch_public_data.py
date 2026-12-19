"""公开数据采集与存档：把语料与商品参数引用的公开来源抓一份原文，便于审计与复现。

语料本身是「公开原文 + 人工校对的结构化摘要」，本脚本负责留下抓取存证：
data/raw/<source_id>.html 与 data/raw/manifest.json（URL、抓取时间、状态码、字节数）。

用法：python -m scripts.fetch_public_data
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

SOURCES = [
    {
        "id": "samr-7day-return",
        "url": "https://www.gov.cn/gongbao/content/2017/content_5216437.htm",
        "used_for": "KB-001 / KB-002 / KB-003 / KB-004 / KB-006 / KB-026：七日无理由退货规则",
    },
    {
        "id": "advertising-law",
        "url": "https://scjgj.beijing.gov.cn/cxfw/flfgcxfw/ggl/202204/t20220401_2646388.html",
        "used_for": "KB-018 / KB-019：广告法第九条、第十七条等合规条款",
    },
    {
        "id": "three-guarantees",
        "url": "https://www.samr.gov.cn/cms_files/filemanager/1647978232/attach/20239/b8b33ac5e321428dac49f961acb139b0.pdf",
        "used_for": "KB-005：部分商品修理更换退货责任规定",
    },
    {
        "id": "apple-iphone17-specs",
        "url": "https://www.apple.com.cn/iphone-17/specs/",
        "used_for": "参数库 iPhone 17：屏幕、重量、容量、芯片、续航、充电、防水",
    },
    {
        "id": "apple-macbook-air-specs",
        "url": "https://www.apple.com.cn/macbook-air/specs/",
        "used_for": "参数库 MacBook Air M3：屏幕、重量、电池、充电",
    },
    {
        "id": "xiaomi-14-specs",
        "url": "https://www.mi.com/xiaomi-14/specs",
        "used_for": "参数库 小米14：屏幕、重量、电池、充电、处理器",
    },
    {
        "id": "redmi-k70-specs",
        "url": "https://www.mi.com/redmi-k70/specs",
        "used_for": "参数库 Redmi K70：屏幕、电池、充电、处理器",
    },
    {
        "id": "huawei-mate60pro-specs",
        "url": "https://consumer.huawei.com/cn/phones/mate60-pro/specs/",
        "used_for": "参数库 华为 Mate 60 Pro：屏幕、重量、电池、充电、防水",
    },
    {
        "id": "jd-help-center",
        "url": "https://help.jd.com/",
        "used_for": "KB-008 / KB-011 / KB-014 / KB-025：平台公开帮助中心规则摘要",
    },
    {
        "id": "tmall-help-center",
        "url": "https://helpcenter.tmall.com/",
        "used_for": "KB-007 / KB-009 / KB-012 / KB-013 / KB-017 / KB-021 / KB-024：平台公开规则摘要",
    },
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}


def fetch(source: dict) -> dict:
    request = urllib.request.Request(source["url"], headers=HEADERS)
    record = {
        "id": source["id"],
        "url": source["url"],
        "used_for": source["used_for"],
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "status": 0,
        "bytes": 0,
        "file": "",
        "error": "",
    }
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            body = response.read()
            record["status"] = response.status
            record["bytes"] = len(body)
            suffix = ".pdf" if source["url"].lower().endswith(".pdf") else ".html"
            path = RAW_DIR / f"{source['id']}{suffix}"
            path.write_bytes(body)
            record["file"] = str(path.relative_to(ROOT))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        record["error"] = str(exc)
    return record


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for source in SOURCES:
        record = fetch(source)
        flag = "OK " if record["status"] == 200 else "ERR"
        print(f"[{flag}] {record['id']:<28} {record['bytes']:>7} bytes  {record['error'][:60]}")
        records.append(record)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": "公开来源原文存档；知识库语料为在此基础上人工校对的结构化摘要，摘要文件见 data/corpus。",
        "sources": records,
    }
    (RAW_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = sum(1 for item in records if item["status"] == 200)
    print(f"\n完成：{ok}/{len(records)} 个来源抓取成功，清单写入 {RAW_DIR / 'manifest.json'}")


if __name__ == "__main__":
    sys.exit(main())
