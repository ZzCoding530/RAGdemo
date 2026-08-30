"""服务编排测试：入库、知识库管理、问答、权限、增量索引、上下架、删除。"""

import pytest

from mini_rag import MiniRAG
from mini_rag.config import (
    KB_DOC_PUBLISHED,
    STATUS_PARSE_FAILED,
    STATUS_PENDING_PUBLISH,
    STATUS_PUBLISHED,
)
from mini_rag.embedding import HashEmbedder
from mini_rag.models import User


class CountingEmbedder:
    def __init__(self):
        self._inner = HashEmbedder()
        self.calls = 0

    def embed(self, texts):
        self.calls += len(texts)
        return self._inner.embed(texts)


def test_ingestion_status_flow(sample_docs):
    r = MiniRAG()
    kb = r.create_kb("k")
    doc_id = r.ingest("员工手册.md", sample_docs["employee"], "md", kb_ids=[kb])
    assert r.get_document(doc_id).status == STATUS_PENDING_PUBLISH
    r.publish(doc_id, kb)
    assert r.get_document(doc_id).status == STATUS_PUBLISHED


def test_parse_failed_status():
    r = MiniRAG()
    kb = r.create_kb("k")
    doc_id = r.ingest("bad.txt", b"\xff\xfe\x00\x01", "txt", kb_ids=[kb])
    assert r.get_document(doc_id).status == STATUS_PARSE_FAILED
    assert r.get_document(doc_id).parse_error


def test_oversize_rejected():
    r = MiniRAG()
    from mini_rag.config import MAX_FILE_SIZE_BYTES
    with pytest.raises(Exception):
        r.ingest("big.txt", b"a" * (MAX_FILE_SIZE_BYTES + 1), "txt")


def test_ask_with_citations(rag, dev_user):
    ans = rag.ask("差旅报销标准是什么", user=dev_user)
    assert not ans.refused
    assert ans.answer
    assert ans.citations
    assert any("[1]" in ans.answer for _ in [0])
    # 引用可解析到真实片段
    for c in ans.citations:
        assert c.chunk_id
        assert c.snippet


def test_ask_refuse_unknown(rag, dev_user):
    ans = rag.ask("公司明年战略是什么", user=dev_user)
    assert ans.refused
    assert "未找到" in ans.refuse_reason or "不足" in ans.refuse_reason


def test_multi_turn_followup(rag, dev_user):
    rag.ask("差旅报销标准是什么", user=dev_user, session_id="s")
    ans = rag.ask("国外呢", user=dev_user, session_id="s")
    assert "差旅" in ans.rewritten_question


def test_permission_isolation(rag, dev_user, compliance_user):
    # 监管条文库仅合规部可见，研发部不应检索到
    ans_dev = rag.ask("处理个人信息需要什么", user=dev_user)
    ans_cmp = rag.ask("处理个人信息需要什么", user=compliance_user)
    assert ans_dev.refused
    assert not ans_cmp.refused


def test_unpublish_removes_from_retrieval(rag, dev_user):
    doc_id = None
    for d in rag.storage.list_documents():
        if d.name == "员工手册.md":
            doc_id = d.id
    ans_before = rag.ask("差旅报销标准是什么", user=dev_user)
    assert not ans_before.refused

    rag.unpublish(doc_id, rag.kb_ids["employee"])
    ans_after = rag.ask("差旅报销标准是什么", user=dev_user)
    assert ans_after.refused

    # 历史引用仍可跳转：原文快照（chunk）仍保留
    cite = ans_before.citations[0]
    assert rag.storage.get_chunk(cite.chunk_id) is not None


def test_delete_document_cleans_up(rag, dev_user):
    doc_id = None
    for d in rag.storage.list_documents():
        if d.name == "员工手册.md":
            doc_id = d.id
    rag.delete_document(doc_id)
    assert rag.get_document(doc_id) is None
    assert rag.storage.list_chunks(doc_id) == []


def test_version_update_incremental_embedding():
    r = MiniRAG(embedder=CountingEmbedder())
    kb = r.create_kb("k")

    doc_v1 = (
        "# 手册\n\n## 第一章\n\n" + "内容A。" * 60 + "\n\n"
        "## 第二章\n\n" + "内容B。" * 60 + "\n\n"
        "## 第三章\n\n" + "内容C。" * 60 + "\n"
    )
    r.add_document("手册.md", doc_v1.encode("utf-8"), "md", kb)
    assert r.get_document(
        [d.id for d in r.storage.list_documents() if d.name == "手册.md"][0]
    ).version == 1

    first_calls = r.embedder.calls
    r.embedder.calls = 0

    # 仅修改第三章内容，前两章不变
    doc_v2 = (
        "# 手册\n\n## 第一章\n\n" + "内容A。" * 60 + "\n\n"
        "## 第二章\n\n" + "内容B。" * 60 + "\n\n"
        "## 第三章\n\n" + "内容C改。" * 60 + "\n"
    )
    r.add_document("手册.md", doc_v2.encode("utf-8"), "md", kb)

    docs = [d for d in r.storage.list_documents() if d.name == "手册.md"]
    assert max(d.version for d in docs) == 2
    # 增量：仅向量化变化的块，远小于全量
    total_children = sum(
        1 for c in r.storage.list_all_chunks() if c.parent_id and c.document_id
    )
    assert r.embedder.calls < total_children
    assert first_calls > r.embedder.calls


def test_knowledge_effective_latency(rag, dev_user):
    # 上传后同一调用内即可检索（同步）
    ans = rag.ask("七天无理由退货的例外情况", user=dev_user)
    assert not ans.refused


def test_feedback_and_knowledge_gap(rag, dev_user):
    rag.ask("公司明年战略是什么", user=dev_user)
    rec = rag.list_qa_records()[0]
    rag.record_feedback(rec.id, "down", "答非所问")
    assert rag.storage.get_qa_record(rec.id).feedback == "down"
    gap_id = rag.mark_knowledge_gap(rec.id)
    assert any(i.id == gap_id and i.label == "gap" for i in rag.list_eval_items())


def test_publish_regression_check(rag):
    doc_id = rag.ingest(
        "新文档.md", "# 新\n\n新增内容说明。".encode("utf-8"), "md",
        kb_ids=[rag.kb_ids["employee"]],
    )
    assert rag.publish_with_regression_check(doc_id, rag.kb_ids["employee"]) is True
    assert rag.get_document(doc_id).status == STATUS_PUBLISHED
