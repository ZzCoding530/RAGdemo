"""切块测试：标题边界、长度、父子块、重叠。"""

from mini_rag.chunking import _split_text, chunk_document
from mini_rag.parsers import parse_document


def test_split_short_text_single():
    assert _split_text("短文本") == ["短文本"]


def test_split_long_text_within_bounds():
    text = "。" * 30 + "这是一个长文本。" + "。" * 30
    pieces = _split_text("内容" * 300)
    for p in pieces:
        assert len(p) <= 520


def test_chunk_parent_child():
    parsed = parse_document("# 标题\n\n正文内容超过二百字。" + "内容" * 80, "md")
    chunks = chunk_document(parsed, "doc1")
    parents = [c for c in chunks if not c.parent_id]
    children = [c for c in chunks if c.parent_id]
    assert parents, "应存在父块"
    assert children, "应存在子块"
    # 子块指向父块
    for c in children:
        assert c.parent_id in {p.id for p in parents}


def test_chunk_heading_preserved():
    parsed = parse_document("## 第三章 差旅报销\n\n差旅报销标准。", "md")
    chunks = chunk_document(parsed, "doc1")
    assert any(c.section == "第三章 差旅报销" for c in chunks)
    assert any(c.heading.endswith("第三章 差旅报销") for c in chunks)
