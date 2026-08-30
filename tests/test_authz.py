"""权限隔离测试。"""

from mini_rag.authz import can_access, visible_kbs
from mini_rag.models import KnowledgeBase, User


def test_empty_scope_allows_all():
    kb = KnowledgeBase(name="公开库")
    assert can_access(User("u", department="任何部门"), kb)


def test_department_whitelist():
    kb = KnowledgeBase(name="合规库", allowed_departments=["合规部"])
    assert can_access(User("u", department="合规部"), kb)
    assert not can_access(User("u", department="研发部"), kb)


def test_role_whitelist():
    kb = KnowledgeBase(name="研发库", allowed_roles=["研发"])
    assert can_access(User("u", roles=["研发"]), kb)
    assert not can_access(User("u", roles=["客服"]), kb)


def test_department_and_role_both():
    kb = KnowledgeBase(name="x", allowed_departments=["合规部"], allowed_roles=["合规"])
    assert can_access(User("u", department="合规部", roles=["合规"]), kb)
    assert not can_access(User("u", department="合规部", roles=["研发"]), kb)


def test_visible_kbs_filter():
    kbs = [
        KnowledgeBase(name="a"),
        KnowledgeBase(name="b", allowed_departments=["合规部"]),
    ]
    got = visible_kbs(User("u", department="研发部"), kbs)
    assert [k.name for k in got] == ["a"]
