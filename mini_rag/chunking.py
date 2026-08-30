"""切块：标题边界优先，单块 200–500 字，块间少量重叠；父子块结构。

- 父块 = 完整章节（标题 + 正文），供 LLM 保留上下文，不参与检索。
- 子块 = 可检索的小片段，通过 parent_id 指回父块。
"""

from __future__ import annotations

import hashlib
import re

from . import config
from .models import Chunk
from .parsers import ParseResult


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_text(text: str) -> list[str]:
    """按句/段边界切分，目标 200–500 字，保留重叠。"""
    text = text.strip()
    if not text:
        return []
    if len(text) <= config.CHUNK_MAX_CHARS:
        return [text]

    raw = re.split(r"(?<=[。！？!?；;\n])", text)
    segs = [s for s in raw if s.strip()]
    pieces: list[str] = []
    cur = ""
    for seg in segs:
        if len(cur) + len(seg) <= config.CHUNK_MAX_CHARS:
            cur += seg
        else:
            if cur.strip():
                pieces.append(cur.strip())
            # 单句过长则硬切
            while len(seg) > config.CHUNK_MAX_CHARS:
                pieces.append(seg[: config.CHUNK_MAX_CHARS].strip())
                seg = seg[config.CHUNK_MAX_CHARS:]
            cur = seg
    if cur.strip():
        pieces.append(cur.strip())

    # 块间重叠，避免语义断裂
    if config.CHUNK_OVERLAP_CHARS > 0 and len(pieces) > 1:
        result = [pieces[0]]
        for i in range(1, len(pieces)):
            prev = pieces[i - 1]
            tail = prev[-config.CHUNK_OVERLAP_CHARS:] if len(prev) > config.CHUNK_OVERLAP_CHARS else prev
            result.append(tail + pieces[i])
        pieces = result
    return pieces


def chunk_document(parsed: ParseResult, document_id: str) -> list[Chunk]:
    """将解析结果切为父子块。返回的列表中，父块 parent_id 为空，子块指向父块。"""
    chunks: list[Chunk] = []
    seq = 0
    for block in parsed.blocks:
        body = (block.body or "").strip()
        heading = (block.heading or "").strip()
        if not body and not heading:
            continue

        section_name = heading.split(" > ")[-1] if heading else ""
        # 父块仅存正文（标题单独存于 heading 字段），避免抽取答案时混入标题行
        parent_text = body

        parent = Chunk(
            document_id=document_id,
            text=parent_text,
            heading=heading,
            section=section_name,
            page=block.page,
            seq=seq,
            parent_id="",
            content_hash=_hash(parent_text),
        )
        chunks.append(parent)
        seq += 1

        for piece in _split_text(body):
            child = Chunk(
                document_id=document_id,
                text=piece,
                heading=heading,
                section=section_name,
                page=block.page,
                seq=seq,
                parent_id=parent.id,
                content_hash=_hash(piece),
            )
            chunks.append(child)
            seq += 1

    return chunks
