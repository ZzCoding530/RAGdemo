"""向量化测试：确定性、余弦相似度。"""

from mini_rag.embedding import HashEmbedder, cosine


def test_embedder_deterministic():
    e = HashEmbedder()
    v1 = e.embed(["差旅报销标准"])[0]
    v2 = e.embed(["差旅报销标准"])[0]
    assert v1 == v2


def test_embedder_dimension():
    e = HashEmbedder(dim=384)
    assert len(e.embed(["x"])[0]) == 384


def test_cosine_similar_high_low():
    e = HashEmbedder()
    a = e.embed(["差旅报销标准是什么"])[0]
    b = e.embed(["差旅报销标准为每人500元"])[0]
    c = e.embed(["量子力学"])[0]
    assert cosine(a, b) > cosine(a, c)


def test_cosine_identical():
    e = HashEmbedder()
    v = e.embed(["内容"])[0]
    assert abs(cosine(v, v) - 1.0) < 1e-6
