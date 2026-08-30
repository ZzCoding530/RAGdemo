"""生成测试：抽取式生成、引用溯源、拒答自评。"""

from mini_rag.generation import ContextEntry, ExtractiveGenerator
from mini_rag.models import Chunk


def _entry(text, doc_name="员工手册.md", section="第三章 差旅报销"):
    parent = Chunk(document_id="d1", text=text, section=section)
    child = Chunk(document_id="d1", text=text, section=section, parent_id=parent.id)
    return ContextEntry(chunk=child, parent=parent, document_name=doc_name, score=0.8)


def test_generate_with_citation():
    gen = ExtractiveGenerator()
    e = _entry("差旅报销标准为每人每天住宿费不超过500元，交通费据实报销。")
    r = gen.generate("差旅报销标准是什么", [e], 0.18)
    assert not r.refused
    assert "[1]" in r.answer
    assert len(r.citations) == 1
    assert r.citations[0].document_name == "员工手册.md"


def test_generate_refuse_when_no_evidence():
    gen = ExtractiveGenerator()
    e = _entry("量子力学是研究微观粒子的物理分支。")
    r = gen.generate("公司明年战略是什么", [e], 0.18)
    assert r.refused


def test_generate_refuse_empty_entries():
    gen = ExtractiveGenerator()
    r = gen.generate("问题", [], 0.18)
    assert r.refused


def test_answer_length_bounded():
    gen = ExtractiveGenerator()
    entries = [_entry("内容" * 400 + "。")]
    r = gen.generate("内容", entries, 0.0)
    assert len(r.answer) <= 400
