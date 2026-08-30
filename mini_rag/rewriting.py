"""查询改写：多轮上下文消解 + HyDE（可选）。

- 多轮：识别「呢 / 国外 / 这个」等指代与省略，合并上一轮主题（如「国外呢」→「差旅标准 国外」）。
- HyDE：真实 LLM 先假设答案再检索；降级实现默认无 HyDE（无 LLM 环境），接口可注入。
"""

from __future__ import annotations

from typing import Callable, Protocol


class Rewriter(Protocol):
    def rewrite(self, question: str, history: list[str]) -> str: ...


_BARE_FOLLOWUP = {
    "它", "他", "她", "这个", "那个", "这些", "那些",
    "国外", "海外", "其他", "还有", "另外", "呢",
}


class FallbackRewriter:
    """降级改写：仅做多轮上下文消解，不做真实 HyDE 生成。"""

    def __init__(self, hyde: Callable[[str], str] | None = None):
        self._hyde = hyde

    def resolve_followup(self, question: str, history: list[str]) -> str:
        q = question.strip()
        prev = history[-1].strip() if history else ""
        if not prev:
            return q
        if q.endswith("呢") or q in _BARE_FOLLOWUP:
            return f"{prev} {q}"
        return q

    def rewrite(self, question: str, history: list[str]) -> str:
        resolved = self.resolve_followup(question, history)
        if self._hyde:
            hyp = self._hyde(resolved)
            if hyp:
                return f"{resolved} {hyp}"
        return resolved
