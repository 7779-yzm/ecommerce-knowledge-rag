"""父子块切片：父块 600 字保上下文，子块 200 字 + 50 字重叠保检索精度。"""
from __future__ import annotations

from ..config import Settings
from ..models import ChildChunk, DocumentMeta, ParentBlock
from .parser import normalize_block_text

BREAK_CHARS = "。！？；\n"


def _split_long_block(text: str, limit: int) -> list[str]:
    """超长普通段落按句子边界切成多段；表格保持整块，避免行列关系断裂。"""
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    buffer = ""
    for sentence in text.replace("\n", "").split("。"):
        sentence = sentence.strip()
        if not sentence:
            continue
        candidate = f"{buffer}{sentence}。" if buffer else f"{sentence}。"
        if len(candidate) > limit and buffer:
            pieces.append(buffer)
            buffer = f"{sentence}。"
        else:
            buffer = candidate
    if buffer:
        pieces.append(buffer)
    return pieces or [text]


def build_parent_blocks(meta: DocumentMeta, blocks: list[dict], settings: Settings) -> list[ParentBlock]:
    parents: list[ParentBlock] = []
    buffer: list[str] = []
    buffer_len = 0
    index = 0

    def flush() -> None:
        nonlocal buffer, buffer_len, index
        text = "\n\n".join(buffer).strip()
        if not text:
            buffer, buffer_len = [], 0
            return
        first = buffer_meta[0]
        parents.append(
            ParentBlock(
                parent_id=f"{meta.doc_id}-P{index:03d}",
                doc_id=meta.doc_id,
                doc_name=meta.title,
                page=first["page"],
                category=meta.category,
                version=meta.version,
                effective_date=meta.effective_date,
                source_url=meta.source_url,
                heading=first["heading"],
                text=text,
            )
        )
        index += 1
        buffer, buffer_len = [], 0

    buffer_meta: list[dict] = []
    for block in blocks:
        text = normalize_block_text(block).strip()
        if not text:
            continue
        segments = [text] if block["type"] == "table" else _split_long_block(text, settings.parent_size)
        for segment in segments:
            if buffer and buffer_len + len(segment) > settings.parent_size:
                flush()
            buffer.append(segment)
            buffer_meta.append({"page": block["page"], "heading": block.get("heading", "")})
            buffer_len += len(segment)
            if block["type"] == "table" and buffer_len >= settings.parent_size:
                flush()
    flush()
    return parents


def _windows(text: str, size: int, overlap: int) -> list[tuple[int, str]]:
    """字符滑窗，优先在句末断开；重叠区保证跨窗口语义连续。"""
    windows: list[tuple[int, str]] = []
    start = 0
    total = len(text)
    while start < total:
        end = min(start + size, total)
        if end < total:
            window = text[start:end]
            cut = max(window.rfind(ch) for ch in BREAK_CHARS)
            if cut >= int(size * 0.5):
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            windows.append((start, piece))
        if end >= total:
            break
        next_start = max(end - overlap, start + 1)
        # 向后对齐到句子起点，避免子块以半个词开头
        while next_start < end and next_start > 0 and text[next_start - 1] not in BREAK_CHARS:
            next_start += 1
            if next_start >= end:
                next_start = max(end - overlap, start + 1)
                break
        start = next_start
    return windows


def build_child_chunks(meta: DocumentMeta, parents: list[ParentBlock], settings: Settings) -> list[ChildChunk]:
    children: list[ChildChunk] = []
    for parent in parents:
        for position, (_, piece) in enumerate(_windows(parent.text, settings.child_size, settings.child_overlap)):
            children.append(
                ChildChunk(
                    chunk_id=f"{parent.parent_id}-C{position:02d}",
                    parent_id=parent.parent_id,
                    doc_id=meta.doc_id,
                    doc_name=meta.title,
                    page=parent.page,
                    category=meta.category,
                    version=meta.version,
                    effective_date=meta.effective_date,
                    source_url=meta.source_url,
                    text=piece,
                    position=position,
                )
            )
    return children
