"""生成：带引用的答案生成 + 拒答自评。

对应「亮点二：拒答 + 引用溯源」。默认提供确定性抽取式生成器（零外部依赖），
同时定义 Generator 接口，可注入真实 LLM（含 HyDE 改写与无依据自评）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from . import config
from .models import Chunk, Citation
from .tokenizer import content_tokens


@dataclass
class ContextEntry:
    """一条用于生成的上下文：子块（引用）+ 父块（上下文）+ 文档名 + 分数。"""

    chunk: Chunk
    parent: Chunk
    document_name: str
    score: float


@dataclass
class GenerationResult:
    answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    refuse_reason: str = ""


class Generator(Protocol):
    def generate(
        self, question: str, entries: list[ContextEntry], threshold: float
    ) -> GenerationResult: ...


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?；;])|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def _overlap(query: str, text: str) -> float:
    qt = set(content_tokens(query))
    if not qt:
        return 0.0
    tt = set(content_tokens(text))
    return sum(1 for t in qt if t in tt) / len(qt)


class ExtractiveGenerator:
    """抽取式降级生成：从父块中挑选与问题最相关的句子，逐句标注来源。

    - 每个结论必须带来源编号，无来源不输出。
    - 无任何句子与问题相关时自评「无依据」，触发拒答。
    """

    def generate(
        self, question: str, entries: list[ContextEntry], threshold: float
    ) -> GenerationResult:
        if not entries:
            return GenerationResult(refused=True, refuse_reason="无可靠依据")

        # 逐句打分（针对父块上下文）
        scored: list[tuple[float, str, ContextEntry]] = []
        for e in entries:
            for sent in _sentences(e.parent.text):
                s = _overlap(question, sent)
                if s > 0:
                    scored.append((s, sent, e))

        if not scored:
            return GenerationResult(refused=True, refuse_reason="生成自评：无依据")

        scored.sort(key=lambda x: x[0], reverse=True)

        # 贪心挑选句子，直到接近 300 字，保持原文顺序
        selected: list[tuple[float, str, ContextEntry]] = []
        total = 0
        seen_sents: set[str] = set()
        for s, sent, e in scored:
            if sent in seen_sents:
                continue
            if total + len(sent) > config.ANSWER_MAX_CHARS and selected:
                continue
            if total + len(sent) > config.ANSWER_MAX_CHARS * 1.2:
                break
            seen_sents.add(sent)
            selected.append((s, sent, e))
            total += len(sent)

        # 按父块出现顺序组织，保持可读
        ordered = sorted(selected, key=lambda x: (entries.index(x[2]), x[0], x[0]))

        citations: list[Citation] = []
        cited_entry_idx: dict[int, int] = {}  # entries.index -> citation index
        parts: list[str] = []
        for s, sent, e in ordered:
            idx = entries.index(e)
            if idx not in cited_entry_idx:
                cited_entry_idx[idx] = len(citations) + 1
                citations.append(
                    Citation(
                        index=len(citations) + 1,
                        document_name=e.document_name,
                        section=e.chunk.section,
                        page=e.chunk.page,
                        chunk_id=e.chunk.id,
                        snippet=e.chunk.text,
                    )
                )
            cite = cited_entry_idx[idx]
            parts.append(f"{sent}[{cite}]")

        answer = "".join(parts)
        if len(answer) > config.ANSWER_MAX_CHARS * 1.2:
            answer = answer[: config.ANSWER_MAX_CHARS]
        return GenerationResult(answer=answer, citations=citations, refused=False)
