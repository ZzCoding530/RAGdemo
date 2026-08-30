"""分词：同时支持英文单词与中文（单字 + 二元组），供 BM25 / Embedding 复用。"""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """将文本切分为检索 token。

    - 英文/数字：按词切分（小写）。
    - 中文：输出单字 + 相邻二元组，兼顾单字命中与词组上下文。
    """
    if not text:
        return []
    text = text.lower()
    tokens: list[str] = []
    for m in re.finditer(r"[a-z0-9]+|[\u4e00-\u9fff]+", text):
        s = m.group()
        if _WORD_RE.fullmatch(s):
            tokens.append(s)
        else:
            tokens.extend(s)
            tokens.extend(s[i : i + 2] for i in range(len(s) - 1))
    return tokens


def char_ngrams(text: str, n: int = 3) -> list[str]:
    """字符级 n-gram，用于 Embedding 的模糊匹配特征（专有名词/编号更有区分度）。"""
    t = text.lower()
    t = re.sub(r"\s+", " ", t)
    if len(t) < n:
        return [t] if t else []
    return [t[i : i + n] for i in range(len(t) - n + 1)]


# 常见停用词（中文虚词/代词/疑问词），用于相关性判断时排除噪声
STOPWORDS = {
    "的", "是", "了", "在", "和", "与", "或", "及", "吗", "呢", "吧", "啊",
    "什么", "怎么", "如何", "为什么", "这", "那", "有", "不", "就", "都", "也",
    "还", "很", "被", "把", "对", "为", "从", "到", "着", "过", "之", "其",
    "等", "一个", "一些", "这个", "那个", "这些", "那些", "可以", "需要", "应该",
}


def content_tokens(text: str) -> list[str]:
    """返回剔除停用词后的内容 token，用于相关性/重叠计算。"""
    return [t for t in tokenize(text) if t not in STOPWORDS]
