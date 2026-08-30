"""运营与评测测试：反馈、知识缺口、评测指标、回归阻断。"""

from mini_rag.ops import compute_metrics, should_block_publish
from mini_rag.models import Answer, Citation, EvalItem


def _answer(refused, answer="答案", citations=None, refuse_reason=""):
    return Answer(
        question="q", answer=answer, refused=refused, citations=citations or [],
        refuse_reason=refuse_reason,
    )


def test_compute_metrics_all():
    items = [
        EvalItem(question="差旅标准", expected_answer="差旅报销标准为500元", label="seed"),
        EvalItem(question="公司战略", expected_answer="", label="no_answer"),
    ]
    answers = [
        _answer(False, "差旅报销标准为每人500元[1]",
                [Citation(index=1, document_name="d", section="s", page=1,
                          chunk_id="c1", snippet="差旅报销标准为每人500元")]),
        _answer(True, refuse_reason="无依据"),
    ]
    m = compute_metrics(items, answers)
    assert m["hit_rate"] == 1.0
    assert m["refusal_correctness"] == 1.0
    assert m["faithfulness"] > 0.5


def test_refusal_correctness_counts_wrong_answer():
    items = [EvalItem(question="公司战略", expected_answer="", label="no_answer")]
    answers = [_answer(False, "我编造了一个答案", [])]
    m = compute_metrics(items, answers)
    assert m["refusal_correctness"] == 0.0


def test_should_block_on_regression():
    prev = {"hit_rate": 0.9, "faithfulness": 0.9, "citation_relevance": 0.9, "refusal_correctness": 0.9}
    new = {"hit_rate": 0.7, "faithfulness": 0.9, "citation_relevance": 0.9, "refusal_correctness": 0.9}
    assert should_block_publish(prev, new, tolerance=0.05)


def test_should_not_block_when_ok():
    prev = {"hit_rate": 0.9, "faithfulness": 0.9, "citation_relevance": 0.9, "refusal_correctness": 0.9}
    new = {"hit_rate": 0.88, "faithfulness": 0.91, "citation_relevance": 0.9, "refusal_correctness": 0.9}
    assert not should_block_publish(prev, new, tolerance=0.05)
