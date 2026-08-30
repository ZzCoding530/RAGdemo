"""检索测试：BM25、向量、RRF 融合、reranker、混合检索编排。"""

from mini_rag.models import Chunk
from mini_rag.retrieval import BM25Index, HybridRetriever, VectorIndex, rrf_fuse
from mini_rag.embedding import HashEmbedder


def _chunk(cid, text, doc_id="d1"):
    return Chunk(document_id=doc_id, text=text, id=cid)


def test_bm25_rank():
    bm = BM25Index()
    bm.add("1", "差旅报销标准为每人每天500元")
    bm.add("2", "量子力学是物理学分支")
    ranked = bm.search("差旅报销标准")
    assert ranked and ranked[0][0] == "1"


def test_bm25_remove():
    bm = BM25Index()
    bm.add("1", "差旅报销标准")
    bm.remove("1")
    assert bm.search("差旅报销标准") == []


def test_vector_rank():
    e = HashEmbedder()
    vi = VectorIndex(e)
    vi.add("1", e.embed(["差旅报销标准为每人500元"])[0])
    vi.add("2", e.embed(["量子力学分支"])[0])
    ranked = vi.search("差旅报销标准")
    assert ranked and ranked[0][0] == "1"


def test_rrf_fuse_merges():
    r1 = [("a", 1.0), ("b", 0.5)]
    r2 = [("b", 1.0), ("a", 0.5)]
    fused = rrf_fuse([r1, r2], k=60)
    ids = [x[0] for x in fused]
    assert set(ids) == {"a", "b"}


def test_hybrid_retriever_filter():
    r = HybridRetriever()
    r.add(_chunk("1", "差旅报销标准为每人500元", doc_id="doc_a"))
    r.add(_chunk("2", "差旅报销流程需上传发票", doc_id="doc_b"))
    res = r.search("差旅报销标准", allowed_document_ids={"doc_a"})
    assert res and all(c.document_id == "doc_a" for c, _ in res)


def test_hybrid_retriever_remove_document():
    r = HybridRetriever()
    r.add(_chunk("1", "差旅报销标准", doc_id="doc_a"))
    r.add(_chunk("2", "请假制度", doc_id="doc_b"))
    r.remove_document("doc_a")
    assert len(r) == 1
