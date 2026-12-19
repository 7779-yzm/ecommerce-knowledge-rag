"""文档解析：Markdown / TXT / PDF / DOCX → 结构化文本块。

表格不直接拍平成纯文本，而是先识别为独立块并转成 Markdown 表格，
再由 chunker 追加「行级描述」，保证行列关系不丢失（对应方案里的表格结构化）。
"""
from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

from ..config import Settings
from ..models import DocumentMeta, ParsedDocument
from ..text import is_table_block, table_to_records

logger = logging.getLogger(__name__)

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    meta: dict[str, str] = {}
    end = -1
    for index in range(1, len(lines)):
        line = lines[index].strip()
        if line == "---":
            end = index
            break
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    if end < 0:
        return {}, text
    return meta, "\n".join(lines[end + 1 :])


def _blocks_from_text(text: str) -> list[dict]:
    """把正文切成 段落 / 标题 / 表格 三类块。"""
    blocks: list[dict] = []
    heading = ""
    buffer: list[str] = []
    table_buffer: list[str] = []

    def flush_paragraph() -> None:
        nonlocal buffer
        if buffer:
            content = "\n".join(buffer).strip()
            if content:
                blocks.append({"type": "text", "text": content, "heading": heading})
            buffer = []

    def flush_table() -> None:
        nonlocal table_buffer
        if table_buffer:
            content = "\n".join(table_buffer).strip()
            if content:
                blocks.append({"type": "table", "text": content, "heading": heading})
            table_buffer = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            flush_paragraph()
            table_buffer.append(stripped)
            continue
        if table_buffer:
            flush_table()
        if not stripped:
            flush_paragraph()
            continue
        match = HEADING.match(stripped)
        if match:
            flush_paragraph()
            heading = match.group(2).strip()
            continue
        buffer.append(stripped)

    flush_paragraph()
    flush_table()
    return blocks


def _pdf_blocks(path: Path) -> tuple[list[dict], dict[str, str]]:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - 依赖可选
        raise RuntimeError("解析 PDF 需要安装 PyMuPDF：pip install pymupdf") from exc

    document = fitz.open(path)
    blocks: list[dict] = []
    for page_index, page in enumerate(document, start=1):
        page_text = page.get_text("text")
        for block in _blocks_from_text(page_text):
            block["page"] = page_index
            blocks.append(block)
    meta = {"title": path.stem, "source": "PDF 原文"}
    return blocks, meta


def _docx_blocks(path: Path) -> tuple[list[dict], dict[str, str]]:
    try:
        from docx import Document as DocxDocument
    except ImportError as exc:  # pragma: no cover - 依赖可选
        raise RuntimeError("解析 DOCX 需要安装 python-docx：pip install python-docx") from exc

    document = DocxDocument(str(path))
    blocks: list[dict] = []
    heading = ""
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        if paragraph.style.name.lower().startswith("heading"):
            heading = text
            continue
        blocks.append({"type": "text", "text": text, "heading": heading})
    for table in document.tables:
        rows = ["| " + " | ".join(cell.text.strip() for cell in row.cells) + " |" for row in table.rows]
        if len(rows) >= 2:
            blocks.append({"type": "table", "text": "\n".join(rows), "heading": heading})
    return blocks, {"title": path.stem, "source": "DOCX 原文"}


def parse_document(path: Path, settings: Settings) -> tuple[ParsedDocument, list[dict]]:
    """解析单个文件，返回空壳文档对象与带元数据的文本块（切片由 chunker 完成）。"""
    digest = file_hash(path)
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        meta_raw, body = _parse_front_matter(raw)
        blocks = _blocks_from_text(body)
    elif suffix == ".pdf":
        blocks, meta_raw = _pdf_blocks(path)
    elif suffix in {".docx", ".doc"}:
        blocks, meta_raw = _docx_blocks(path)
    else:
        raise RuntimeError(f"不支持的文件类型：{suffix}")

    doc_id = meta_raw.get("doc_id") or path.stem.split("-")[0]
    meta = DocumentMeta(
        doc_id=doc_id,
        title=meta_raw.get("title") or path.stem,
        category=meta_raw.get("category", "未分类"),
        dept=meta_raw.get("dept", ""),
        version=meta_raw.get("version", "v1.0"),
        effective_date=meta_raw.get("effective_date", ""),
        source=meta_raw.get("source", ""),
        source_url=meta_raw.get("source_url", ""),
        file_name=path.name,
        file_hash=digest,
    )
    return ParsedDocument(meta=meta, parents=[], children=[]), _attach_blocks(meta, blocks, settings)


def _attach_blocks(meta: DocumentMeta, blocks: list[dict], settings: Settings) -> list[dict]:
    """补齐页码（PDF 用真实页码，文本按字数估算），供 chunker 使用。"""
    offset = 0
    for block in blocks:
        if "page" not in block:
            block["page"] = 1 + offset // settings.page_chars
        offset += len(block["text"])
    return blocks


def table_rows_as_sentences(table_text: str) -> list[str]:
    """把表格数据行转成「列名：值」的句子，提升表格类问题的召回率。"""
    header, records = table_to_records(table_text)
    if not header:
        return []
    sentences: list[str] = []
    for record in records:
        if len(record) != len(header):
            continue
        parts = [f"{header[i]}为{record[i]}" for i in range(len(header)) if record[i]]
        if parts:
            sentences.append("该行数据：" + "，".join(parts) + "。")
    return sentences


def build_table_block_text(table_text: str) -> str:
    """表格块入库文本 = 原始 Markdown 表格 + 行级描述（双份，兼顾结构与语义匹配）。"""
    sentences = table_rows_as_sentences(table_text)
    if not sentences:
        return table_text
    return table_text + "\n\n表格行级说明：\n" + "\n".join(sentences)


def normalize_block_text(block: dict) -> str:
    if block["type"] == "table":
        return build_table_block_text(block["text"])
    return block["text"]
