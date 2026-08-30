"""混合检索：BM25 关键词召回 + 向量语义召回，RRF 融合，再经 reranker 精排。

对应「亮点一：混合检索 + RRF 融合 + reranker」。
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Protocol, Sequence

from . import config
from .embedding import Embedder, HashEmbedder, cosine
from .models import Chunk
from .tokenizer import content_tokens, tokenize


# --------------------------------------------------------------------------- #
# BM25
# --------------------------------------------------------------------------- #
class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._docs: dict[str, list[str]] = {}
        self._df: dict[str, int] = defaultdict(int)
        self._dl: dict[str, int] = {}
        self._N = 0
        self._avgdl = 0.0

    def add(self, doc_id: str, text: str) -> None:
        self.remove(doc_id)
        tokens = tokenize(text)
        if not tokens:
            return
        self._docs[doc_id] = tokens
        self._dl[doc_id] = len(tokens)
        seen: set[str] = set()
        for t in tokens:
            if t not in seen:
                self._df[t] += 1
                seen.add(t)
        self._N = len(self._docs)
        self._avgdl = sum(self._dl.values()) / self._N

    def remove(self, doc_id: str) -> None:
        if doc_id not in self._docs:
            return
        for t in set(self._docs[doc_id]):
            self._df[t] -= 1
            if self._df[t] <= 0:
                del self._df[t]
        del self._docs[doc_id]
        del self._dl[doc_id]
        self._N = len(self._docs)
        self._avgdl = (sum(self._dl.values()) / self._N) if self._N else 0.0

    def _score(self, query_tokens: list[str], doc_id: str) -> float:
        tokens = self._docs[doc_id]
        dl = self._dl[doc_id]
        if dl == 0:
            return 0.0
        tf_map: dict[str, int] = defaultdict(int)
        for t in tokens:
            tf_map[t] += 1
        score = 0.0
        for t in set(query_tokens):
            df = self._df.get(t, 0)
            if df == 0:
                continue
            tf = tf_map.get(t, 0)
            if tf == 0:
                continue
            idf = math.log((self._N - df + 0.5) / (df + 0.5) + 1)
            denom = tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
            score += idf * tf * (self.k1 + 1) / denom
        return score

    def search(self, query: str, top_n: int = 50) -> list[tuple[str, float]]:
        qt = tokenize(query)
        if not qt:
            return []
        scored = [(did, self._score(qt, did)) for did in self._docs]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]


# --------------------------------------------------------------------------- #
# 向量索引
# --------------------------------------------------------------------------- #
class VectorIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self._vecs: dict[str, list[float]] = {}

    def add(self, doc_id: str, vector: Sequence[float]) -> None:
        self._vecs[doc_id] = list(vector)

    def remove(self, doc_id: str) -> None:
        self._vecs.pop(doc_id, None)

    def search(self, query: str, top_n: int = 50) -> list[tuple[str, float]]:
        qv = self.embedder.embed([query])[0]
        scored = [(did, cosine(qv, v)) for did, v in self._vecs.items()]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]


# --------------------------------------------------------------------------- #
# RRF 融合
# --------------------------------------------------------------------------- #
def rrf_fuse(ranked_lists: Sequence[Sequence[tuple[str, float]]], k: int = None) -> list[tuple[str, float]]:
    k = k if k is not None else config.RRF_K
    scores: dict[str, float] = defaultdict(float)
    for lst in ranked_lists:
        for rank, (doc_id, _score) in enumerate(lst, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused


# --------------------------------------------------------------------------- #
# Reranker
# --------------------------------------------------------------------------- #
class Reranker(Protocol):
    def rerank(self, query: str, texts: list[str]) -> list[float]: ...


def _lexical_overlap(query: str, text: str) -> float:
    qt = set(content_tokens(query))
    if not qt:
        return 0.0
    tt = set(content_tokens(text))
    return sum(1 for t in qt if t in tt) / len(qt)


class HybridReranker:
    """降级精排：语义余弦 + 词面覆盖 各占一半。可替换为 bge-reranker 等真实模型。"""

    def __init__(self, embedder: Embedder):
        self.embedder = embedder

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        qv = self.embedder.embed([query])[0]
        cvs = self.embedder.embed(texts)
        return [
            0.5 * cosine(qv, cv) + 0.5 * _lexical_overlap(query, t)
            for cv, t in zip(cvs, texts)
        ]


# --------------------------------------------------------------------------- #
# 混合检索编排
# --------------------------------------------------------------------------- #
class HybridRetriever:
    def __init__(self, embedder: Embedder | None = None, reranker: Reranker | None = None):
        self.embedder = embedder or HashEmbedder()
        self.reranker = reranker or HybridReranker(self.embedder)
        self.bm25 = BM25Index()
        self.vector = VectorIndex(self.embedder)
        self._chunks: dict[str, Chunk] = {}

    def add(self, chunk: Chunk, embedding: Sequence[float] | None = None) -> None:
        vec = list(embedding) if embedding is not None else self.embedder.embed([chunk.text])[0]
        self.bm25.add(chunk.id, chunk.text)
        self.vector.add(chunk.id, vec)
        self._chunks[chunk.id] = chunk

    def remove(self, chunk_id: str) -> None:
        self.bm25.remove(chunk_id)
        self.vector.remove(chunk_id)
        self._chunks.pop(chunk_id, None)

    def remove_document(self, document_id: str) -> None:
        for cid in [cid for cid, c in self._chunks.items() if c.document_id == document_id]:
            self.remove(cid)

    def __len__(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self.bm25 = BM25Index()
        self.vector = VectorIndex(self.embedder)
        self._chunks = {}

    def search(
        self,
        query: str,
        allowed_document_ids: set[str] | None = None,
        top_n: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        top_n = top_n or config.TOP_N_GENERATION
        bm25_ranked = self.bm25.search(query, 50)
        vec_ranked = self.vector.search(query, 50)

        fused = rrf_fuse([bm25_ranked, vec_ranked])
        if allowed_document_ids is not None:
            fused = [x for x in fused if self._chunks.get(x[0]) and
                     self._chunks[x[0]].document_id in allowed_document_ids]

        candidates = fused[: config.TOP_N_RETRIEVAL]
        if not candidates:
            return []

        ids = [cid for cid, _ in candidates]
        texts = [self._chunks[cid].text for cid in ids]
        scores = self.reranker.rerank(query, texts)
        ranked = sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)
        return [(self._chunks[cid], score) for cid, score in ranked[:top_n]]
