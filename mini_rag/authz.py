"""权限隔离：按部门 / 角色配置知识库可见范围，检索前过滤。

对应「亮点四：权限隔离」。空范围 = 全量可见；非空 = 白名单。
"""

from __future__ import annotations

from .models import KnowledgeBase, User


def can_access(user: User, kb: KnowledgeBase) -> bool:
    """判断用户是否可见某知识库。"""
    if kb.allowed_departments and user.department not in kb.allowed_departments:
        return False
    if kb.allowed_roles and not (set(user.roles) & set(kb.allowed_roles)):
        return False
    return True


def visible_kbs(user: User, kbs: list[KnowledgeBase]) -> list[KnowledgeBase]:
    return [kb for kb in kbs if can_access(user, kb)]
