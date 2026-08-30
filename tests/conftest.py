"""pytest 共享夹具：构建一个带多知识库、多用户的知识库问答引擎。"""

from __future__ import annotations

import pytest

from mini_rag import MiniRAG
from mini_rag.models import User

EMPLOYEE_HANDBOOK = """# 员工手册

## 第三章 差旅报销

差旅报销标准为每人每天住宿费不超过500元，交通费据实报销。

### 国外出差

国外出差住宿费标准为每人每天不超过200美元。

## 第四章 请假制度

员工请假需提前一天在系统提交申请，病假需提供医院证明。

## 第五章 报销流程

报销需在系统中填写报销单并上传发票，财务审核通过后打款。
"""

CUSTOMER_SERVICE = """# 客服话术手册

## 售后政策

### 七天无理由退货

七天无理由退货适用于未使用且包装完好的商品。

#### 例外情况

以下商品不支持七天无理由退货：定制商品、生鲜食品、已拆封的软件。
"""

COMPLIANCE = """# 监管条文库

## 数据合规

### 个人信息保护

处理个人信息应当取得个人同意，并告知处理目的、方式和范围。
"""


@pytest.fixture
def sample_docs():
    return {
        "employee": EMPLOYEE_HANDBOOK.encode("utf-8"),
        "customer": CUSTOMER_SERVICE.encode("utf-8"),
        "compliance": COMPLIANCE.encode("utf-8"),
    }


@pytest.fixture
def rag(sample_docs):
    r = MiniRAG()
    kb_employee = r.create_kb("员工手册库")
    kb_customer = r.create_kb("客服话术库")
    kb_compliance = r.create_kb("监管条文库", allowed_departments=["合规部"])
    kb_rd = r.create_kb("研发内部库", allowed_roles=["研发"])

    r.add_document("员工手册.md", sample_docs["employee"], "md", kb_employee)
    r.add_document("客服话术.md", sample_docs["customer"], "md", kb_customer)
    r.add_document("监管条文.md", sample_docs["compliance"], "md", kb_compliance)

    r.kb_ids = {
        "employee": kb_employee,
        "customer": kb_customer,
        "compliance": kb_compliance,
        "rd": kb_rd,
    }
    return r


@pytest.fixture
def dev_user():
    return User(user_id="u_dev", department="研发部", roles=["研发"])


@pytest.fixture
def compliance_user():
    return User(user_id="u_cmp", department="合规部", roles=["合规"])


@pytest.fixture
def cs_user():
    return User(user_id="u_cs", department="客服部", roles=[])
