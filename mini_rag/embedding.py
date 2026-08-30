"""向量化（Embedding）。

默认提供纯标准库的确定性哈希向量化（零外部依赖、可复现），
同时定义 Embedder 接口，可注入真实 embedding 模型（如 bge / OpenAI）。
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol, Sequence

from .tokenizer import char_ngrams, tokenize


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """确定性哈希向量化：词元 + 字符 n-gram 特征哈希到固定维度，L2 归一化。

    专有名词、编号、型号这类关键词通过字符 n-gram 保留区分度。
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            idx = int(hashlib.md5(("w:" + tok).encode("utf-8")).hexdigest(), 16) % self.dim
            vec[idx] += 1.0
        for ng in char_ngrams(text, 3):
            idx = int(hashlib.md5(("c:" + ng).encode("utf-8")).hexdigest(), 16) % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]
