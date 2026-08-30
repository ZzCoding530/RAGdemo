"""数据模型：文档、知识库、切块、问答记录、评测集等。

使用 dataclass + asdict/fromdict，便于持久化到 SQLite。
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any


def _new_id() -> str:
    return uuid.uuid4().hex


def _now() -> float:
    return time.time()


@dataclass
class Document:
    """知识库文档。snapshot 保存原文快照，供历史引用溯源（下架后仍可跳转）。"""

    name: str
    format: str
    size_bytes: int = 0
    sha256: str = ""
    status: str = "上传中"
    snapshot: str = ""          # 原文快照路径
    version: int = 1
    parse_error: str = ""       # 解析失败原因
    id: str = field(default_factory=_new_id)
    created_at: float = field(default_factory=_now)
    updated_at: float = field(default_factory=_now)


@dataclass
class KnowledgeBase:
    name: str
    description: str = ""
    allowed_departments: list[str] = field(default_factory=list)  # 空 = 全员可见
    allowed_roles: list[str] = field(default_factory=list)        # 空 = 全角色可见
    id: str = field(default_factory=_new_id)
    created_at: float = field(default_factory=_now)


@dataclass
class Chunk:
    """切块。child 通过 parent_id 指向父块，形成父子块结构。"""

    document_id: str
    text: str
    heading: str = ""            # 标题路径，如 "员工手册 > 第三章 差旅"
    section: str = ""            # 章节名
    page: int = 0
    seq: int = 0
    parent_id: str = ""          # 空 = 父块；非空 = 子块
    content_hash: str = ""       # 内容指纹，用于块级增量 diff
    embedding: list[float] = field(default_factory=list)
    id: str = field(default_factory=_new_id)
    created_at: float = field(default_factory=_now)


@dataclass
class User:
    user_id: str
    department: str = ""
    roles: list[str] = field(default_factory=list)


@dataclass
class Citation:
    """答案中的一处引用溯源。"""

    index: int                # 上标编号
    document_name: str
    section: str
    page: int
    chunk_id: str
    snippet: str              # 片段原文


@dataclass
class Answer:
    question: str
    answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    refuse_reason: str = ""
    recommendations: list[str] = field(default_factory=list)  # 拒答时相近问题
    kb_ids: list[str] = field(default_factory=list)
    rewritten_question: str = ""
    scores: list[float] = field(default_factory=list)  # 命中的精排分数（用于评测）

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class QARecord:
    question: str
    answer: str
    citations: list[dict]
    kb_ids: list[str]
    user_id: str = ""
    session_id: str = ""
    refused: bool = False
    feedback: str = ""           # "", "up", "down"
    feedback_reason: str = ""    # 答非所问 / 引用错误 / 信息过时
    rewritten_question: str = ""
    id: str = field(default_factory=_new_id)
    created_at: float = field(default_factory=_now)


@dataclass
class EvalItem:
    question: str
    expected_answer: str = ""
    label: str = "seed"          # seed=人工种子; badcase=坏例; gap=知识缺口
    id: str = field(default_factory=_new_id)
    created_at: float = field(default_factory=_now)
