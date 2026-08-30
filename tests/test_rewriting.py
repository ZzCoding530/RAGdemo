"""查询改写测试：多轮上下文消解。"""

from mini_rag.rewriting import FallbackRewriter


def test_followup_resolves():
    r = FallbackRewriter()
    out = r.rewrite("国外呢", ["差旅报销标准是什么"])
    assert "差旅报销标准" in out and "国外" in out


def test_followup_bare_pronoun():
    r = FallbackRewriter()
    out = r.rewrite("国外", ["差旅报销标准是什么"])
    assert "差旅报销标准" in out


def test_new_question_not_resolved():
    r = FallbackRewriter()
    out = r.rewrite("请假制度是什么", ["差旅报销标准是什么"])
    assert out == "请假制度是什么"


def test_no_history():
    r = FallbackRewriter()
    assert r.rewrite("国外呢", []) == "国外呢"
