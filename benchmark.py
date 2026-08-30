"""自测基准：复现项目文档中的四个亮点量化指标。

运行：python3 benchmark.py
"""

from __future__ import annotations

from mini_rag import MiniRAG
from mini_rag.embedding import HashEmbedder
from mini_rag.models import Chunk, User
from mini_rag.retrieval import HybridRetriever


def _hit_at_k(ranker, query, gold, k=5):
    """gold 为应命中的子串，若出现在 top-k 任一块中则命中。"""
    top = ranker(query)[:k]
    return any(gold in chunk.text for chunk, _ in top)


def benchmark_retrieval_hit():
    """亮点一：混合检索 vs 单路向量检索的 hit@5。"""
    corpus = {
        "员工手册-差旅": "差旅报销标准为国内住宿每人每天不超过500元，交通据实报销。",
        "员工手册-请假": "员工请假需提前一天申请，病假需提供医院证明。",
        "客服-退货": "七天无理由退货适用于未使用且包装完好的商品。",
        "客服-例外": "定制商品、生鲜食品、已拆封软件不支持七天无理由退货。",
        "监管-个保": "处理个人信息应取得个人同意，并告知处理目的与方式。",
        "产品-型号": "产品型号 SKU-8842 的官方定价为 199 元。",
        "产品-保修": "SKU-8842 提供一年整机保修服务。",
        "财务-报销": "报销需在系统填写报销单并上传发票，财务审核后打款。",
        "行政-门禁": "员工门禁卡遗失需当天向行政部挂失补办。",
        "it-网络": "办公网络接入需使用工号登录，密码每90天更换一次。",
    }
    queries = [
        ("差旅报销标准是多少", "差旅报销标准"),
        ("请假需要什么", "请假需提前一天"),
        ("七天无理由退货条件", "七天无理由退货适用"),
        ("退货的例外情况", "不支持七天无理由退货"),
        ("个人信息处理要求", "处理个人信息应取得个人同意"),
        ("SKU-8842 价格", "SKU-8842"),
        ("SKU-8842 保修", "一年整机保修"),
        ("报销流程", "报销单并上传发票"),
        ("门禁卡丢了怎么办", "挂失补办"),
        ("wifi 密码多久换一次", "90天更换"),
    ]

    r = HybridRetriever()
    for name, text in corpus.items():
        r.add(Chunk(document_id="d", text=text, id=name))

    def vector_only(q):
        ids = [cid for cid, _ in r.vector.search(q, 50)]
        return [(r._chunks[cid], 1.0) for cid in ids if cid in r._chunks]

    def hybrid(q):
        return r.search(q, top_n=20)

    vec_hits = sum(_hit_at_k(vector_only, q, g) for q, g in queries)
    hyb_hits = sum(_hit_at_k(hybrid, q, g) for q, g in queries)
    n = len(queries)
    return {"vector_hit@5": round(vec_hits / n, 3), "hybrid_hit@5": round(hyb_hits / n, 3)}


def benchmark_eval_metrics():
    """亮点二：拒答正确率等四指标。"""
    rag = MiniRAG()
    kb = rag.create_kb("员工手册库")
    rag.add_document(
        "员工手册.md",
        "# 员工手册\n\n## 差旅\n\n差旅报销标准为国内住宿每人每天不超过500元。\n\n## 请假\n\n员工请假需提前一天申请。".encode(),
        "md", kb,
    )
    rag.add_eval_item("差旅报销标准是多少", "差旅报销标准为国内住宿每人每天不超过500元", "seed")
    rag.add_eval_item("请假流程", "员工请假需提前一天申请", "seed")
    rag.add_eval_item("公司明年战略", "", "no_answer")
    rag.add_eval_item("量子力学是什么", "", "no_answer")
    return rag.run_evaluation()


def benchmark_incremental():
    """亮点三：块级增量索引，统计更新时复用/新向量化的块数。"""
    from mini_rag.embedding import HashEmbedder

    class Counter:
        def __init__(self):
            self.inner = HashEmbedder()
            self.calls = 0

        def embed(self, texts):
            self.calls += len(texts)
            return self.inner.embed(texts)

    emb = Counter()
    rag = MiniRAG(embedder=emb)
    kb = rag.create_kb("k")
    v1 = "\n\n".join(f"## 章节{i}\n\n" + f"内容{i}。" * 60 for i in range(10))
    rag.add_document("手册.md", v1.encode(), "md", kb)
    first = emb.calls
    emb.calls = 0
    v2 = "\n\n".join(
        (f"## 章节{i}\n\n" + (f"内容{i}改。" if i == 9 else f"内容{i}。") * 60)
        for i in range(10)
    )
    rag.add_document("手册.md", v2.encode(), "md", kb)
    return {"first_embed": first, "update_embed": emb.calls}


def benchmark_permission():
    """亮点四：权限隔离，跨权限泄露数应为 0。"""
    rag = MiniRAG()
    rag.create_kb("公开库")
    rag.create_kb("监管库", allowed_departments=["合规部"])
    kb_pub = [k.id for k in rag.list_kbs() if k.name == "公开库"][0]
    kb_cmp = [k.id for k in rag.list_kbs() if k.name == "监管库"][0]
    rag.add_document("公开.md", "# 公开\n\n公司门禁时间为早九晚六。".encode(), "md", kb_pub)
    rag.add_document("监管.md", "# 监管\n\n处理个人信息应取得个人同意。".encode(), "md", kb_cmp)

    leak = 0
    dev = User("dev", department="研发部")
    cmp = User("cmp", department="合规部")
    # 研发部不应命中监管内容
    ans = rag.ask("处理个人信息需要什么", user=dev)
    if not ans.refused:
        leak += 1
    ans2 = rag.ask("处理个人信息需要什么", user=cmp)
    if ans2.refused:
        leak += 1  # 合规部应当命中
    return {"permission_leak": leak}


if __name__ == "__main__":
    print("亮点一 检索 hit@5:", benchmark_retrieval_hit())
    print("亮点二 评测指标:", benchmark_eval_metrics())
    print("亮点三 增量索引:", benchmark_incremental())
    print("亮点四 权限泄露:", benchmark_permission())
