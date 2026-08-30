"""评测指标计算：答案忠实度、引用相关性、命中率、拒答正确率。

（对应需求文档第 6 节「准确率定义与评测」）。真实 LLM-as-judge 评测需外部模型，
此处提供确定性、可复现的降级实现。
"""

from __future__ import annotations

import re

from .models import Answer, EvalItem
from .tokenizer import content_tokens

# 评测集标签：no_answer = 应拒答；seed/badcase/gap = 应作答（gap 表示知识缺口，仍应拒答）
_SHOULD_REFUSE_LABELS = {"no_answer", "gap"}


def _token_coverage(text: str, source: str) -> float:
    """text 中有多大比例的内容 token 出现在 source 中（0~1）。"""
    tt = set(content_tokens(text))
    if not tt:
        return 0.0
    ss = set(content_tokens(source))
    return sum(1 for t in tt if t in ss) / len(tt)


def _answer_faithful(ans: Answer) -> float:
    """答案被引用片段支持的程度 = 答案 token 被引用片段覆盖的比例。"""
    cited = " ".join(c.snippet for c in ans.citations)
    answer_clean = re.sub(r"\[\d+\]", "", ans.answer)
    if not answer_clean.strip():
        return 1.0 if not ans.answer else 0.0
    return _token_coverage(answer_clean, cited)


def _citation_relevant(question: str, snippet: str) -> float:
    """引用片段与问题的相关程度 = 问题 token 被片段覆盖的比例。"""
    return _token_coverage(question, snippet)


def compute_metrics(items: list[EvalItem], answers: list[Answer]) -> dict:
    """计算四指标。items 与 answers 一一对应。"""
    n = len(items)
    faithful_sum = 0.0
    answered = 0
    relevant_sum = 0.0
    total_cites = 0
    hit = 0
    should_hit = 0
    correct_refuse = 0
    should_refuse = 0

    for item, ans in zip(items, answers):
        if item.label in _SHOULD_REFUSE_LABELS:
            should_refuse += 1
            if ans.refused:
                correct_refuse += 1
        else:
            should_hit += 1
            if not ans.refused:
                hit += 1
                answered += 1
                faithful_sum += _answer_faithful(ans)
            for c in ans.citations:
                total_cites += 1
                relevant_sum += _citation_relevant(item.question, c.snippet)

    return {
        "faithfulness": round(faithful_sum / answered, 4) if answered else 0.0,
        "citation_relevance": round(relevant_sum / total_cites, 4) if total_cites else 0.0,
        "hit_rate": round(hit / should_hit, 4) if should_hit else 0.0,
        "refusal_correctness": round(correct_refuse / should_refuse, 4) if should_refuse else 1.0,
        "n": n,
    }


def should_block_publish(prev: dict, new: dict, tolerance: float = 0.05) -> bool:
    """关键指标相对基线劣化超过 tolerance 则阻断发布。"""
    for key in ("faithfulness", "citation_relevance", "hit_rate", "refusal_correctness"):
        if key in prev and key in new:
            if new[key] < prev[key] - tolerance:
                return True
    return False
