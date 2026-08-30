"""服务编排：入库流水线、知识库管理、问答服务、权限过滤、运营评测。"""

from __future__ import annotations

import hashlib
import threading
from collections import defaultdict
from typing import Sequence

from . import config
from .authz import can_access
from .chunking import chunk_document
from .embedding import Embedder, HashEmbedder
from .generation import ContextEntry, ExtractiveGenerator, Generator, GenerationResult
from .models import (
    Answer,
    Citation,
    Chunk,
    Document,
    EvalItem,
    KnowledgeBase,
    QARecord,
    User,
    _now,
)
from .parsers import ParseError, parse_document
from .retrieval import HybridRetriever, Reranker
from .rewriting import FallbackRewriter, Rewriter
from .storage import Storage


class MiniRAG:
    """RAG 知识库问答引擎。"""

    def __init__(
        self,
        storage_path: str = ":memory:",
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        generator: Generator | None = None,
        rewriter: Rewriter | None = None,
        hyde=None,
    ):
        self.storage = Storage(storage_path)
        self.embedder = embedder or HashEmbedder()
        self.retriever = HybridRetriever(self.embedder, reranker)
        self.generator = generator or ExtractiveGenerator()
        self.rewriter = rewriter or FallbackRewriter(hyde)
        self.retrieval_available = True
        self._sessions: dict[str, list[str]] = defaultdict(list)
        self._build_index()

    # ------------------------------------------------------------------ #
    # 索引
    # ------------------------------------------------------------------ #
    def _active_document_ids(self) -> set[str]:
        rows = self.storage.conn.execute(
            "SELECT DISTINCT document_id FROM doc_kb WHERE status=?",
            (config.KB_DOC_PUBLISHED,),
        ).fetchall()
        return {r["document_id"] for r in rows}

    def _build_index(self) -> None:
        """从存储重建检索索引：仅索引已上架文档的子块，复用已持久化的向量，不重新向量化。"""
        self.retriever.clear()
        active = self._active_document_ids()
        for c in self.storage.list_all_chunks():
            if c.parent_id and c.document_id in active and c.embedding:
                self.retriever.add(c, c.embedding)

    # ------------------------------------------------------------------ #
    # 知识库管理
    # ------------------------------------------------------------------ #
    def create_kb(
        self,
        name: str,
        description: str = "",
        allowed_departments: Sequence[str] | None = None,
        allowed_roles: Sequence[str] | None = None,
    ) -> str:
        kb = KnowledgeBase(
            name=name,
            description=description,
            allowed_departments=list(allowed_departments or []),
            allowed_roles=list(allowed_roles or []),
        )
        self.storage.upsert_kb(kb)
        return kb.id

    def list_kbs(self) -> list[KnowledgeBase]:
        return self.storage.list_kbs()

    def get_kb(self, kb_id: str) -> KnowledgeBase | None:
        return self.storage.get_kb(kb_id)

    def list_kb_documents(self, kb_id: str) -> list[tuple[Document, str]]:
        result = []
        for doc_id, status in self.storage.list_kb_documents(kb_id):
            doc = self.storage.get_document(doc_id)
            if doc:
                result.append((doc, status))
        return result

    # ------------------------------------------------------------------ #
    # 入库流水线
    # ------------------------------------------------------------------ #
    def ingest(
        self,
        name: str,
        data: bytes,
        fmt: str,
        kb_ids: Sequence[str] | None = None,
        async_: bool = False,
    ) -> str:
        fmt = (fmt or "").lower().lstrip(".")
        if fmt not in config.SUPPORTED_FORMATS:
            raise ParseError(f"不支持的格式：{fmt}")
        if len(data) > config.MAX_FILE_SIZE_BYTES:
            raise ParseError(f"文件超过大小限制 {config.MAX_FILE_SIZE_BYTES} 字节")

        sha = hashlib.sha256(data).hexdigest()
        prev = self._find_prev_version(name)
        version = (prev.version + 1) if prev else 1

        doc = Document(
            name=name, format=fmt, size_bytes=len(data), sha256=sha,
            status=config.STATUS_UPLOADING, version=version,
        )
        self.storage.upsert_document(doc)
        self.storage.add_version(doc.id, version, sha)
        for kb_id in kb_ids or []:
            self.storage.set_doc_kb(doc.id, kb_id, config.KB_DOC_UNPUBLISHED)

        if async_:
            t = threading.Thread(target=self._process_document, args=(doc.id, data, prev), daemon=True)
            t.start()
        else:
            self._process_document(doc.id, data, prev)
        return doc.id

    def _find_prev_version(self, name: str) -> Document | None:
        candidates = [d for d in self.storage.list_documents() if d.name == name]
        if not candidates:
            return None
        return max(candidates, key=lambda d: d.version)

    def _process_document(self, doc_id: str, data: bytes, prev: Document | None) -> None:
        doc = self.storage.get_document(doc_id)
        doc.status = config.STATUS_PARSING
        doc.updated_at = _now()
        self.storage.upsert_document(doc)

        try:
            parsed = parse_document(data, doc.format)
        except ParseError as e:
            doc.status = config.STATUS_PARSE_FAILED
            doc.parse_error = str(e)
            doc.updated_at = _now()
            self.storage.upsert_document(doc)
            return

        chunks = chunk_document(parsed, doc_id)
        children = [c for c in chunks if c.parent_id]

        # 块级增量：复用上一版本内容哈希相同的子块向量，仅向量化新增/变化块
        prev_embed: dict[str, list[float]] = {}
        if prev:
            for pc in self.storage.list_chunks(prev.id):
                if pc.parent_id and pc.embedding:
                    prev_embed[pc.content_hash] = pc.embedding
        for c in children:
            if c.content_hash in prev_embed:
                c.embedding = prev_embed[c.content_hash]
            else:
                c.embedding = self.embedder.embed([c.text])[0]

        self.storage.upsert_chunks(chunks)
        doc.status = config.STATUS_PENDING_PUBLISH
        doc.updated_at = _now()
        self.storage.upsert_document(doc)

    def add_document(self, name: str, data: bytes, fmt: str, kb_id: str) -> str:
        """入库并立即上架到指定知识库（版本更新时下架旧版本）。"""
        doc_id = self.ingest(name, data, fmt, kb_ids=[kb_id])
        # 存在旧版本则下架（旧版本索引待下线）
        for d in self.storage.list_documents():
            if d.id != doc_id and d.name == name:
                for kb in self.storage.list_document_kbs(d.id):
                    self.storage.set_doc_kb(d.id, kb, config.KB_DOC_UNPUBLISHED)
        self.publish(doc_id, kb_id)
        return doc_id

    def publish(self, doc_id: str, kb_id: str) -> None:
        self.storage.set_doc_kb(doc_id, kb_id, config.KB_DOC_PUBLISHED)
        doc = self.storage.get_document(doc_id)
        if doc:
            doc.status = config.STATUS_PUBLISHED
            doc.updated_at = _now()
            self.storage.upsert_document(doc)
        self._build_index()

    def unpublish(self, doc_id: str, kb_id: str) -> None:
        self.storage.set_doc_kb(doc_id, kb_id, config.KB_DOC_UNPUBLISHED)
        self._build_index()

    def delete_document(self, doc_id: str) -> None:
        # 删除为二次确认操作，调用方需先确认；此处同步清理索引与原文快照
        self.storage.delete_document(doc_id)
        self._build_index()

    def get_document(self, doc_id: str) -> Document | None:
        return self.storage.get_document(doc_id)

    # ------------------------------------------------------------------ #
    # 权限
    # ------------------------------------------------------------------ #
    def _visible_kbs(self, user: User | None, kb_ids: Sequence[str] | None = None) -> list[KnowledgeBase]:
        kbs = self.storage.list_kbs()
        if user is not None:
            kbs = [kb for kb in kbs if can_access(user, kb)]
        if kb_ids:
            kbs = [kb for kb in kbs if kb.id in kb_ids]
        return kbs

    def _visible_document_ids(self, user: User | None, kb_ids: Sequence[str] | None = None) -> set[str]:
        docs: set[str] = set()
        for kb in self._visible_kbs(user, kb_ids):
            for doc_id, status in self.storage.list_kb_documents(kb.id):
                if status == config.KB_DOC_PUBLISHED:
                    docs.add(doc_id)
        return docs

    # ------------------------------------------------------------------ #
    # 问答
    # ------------------------------------------------------------------ #
    def ask(
        self,
        question: str,
        user: User | None = None,
        kb_ids: Sequence[str] | None = None,
        session_id: str = "",
    ) -> Answer:
        history = self._sessions.get(session_id, [])
        rewritten = self.rewriter.rewrite(question, history)

        if not self.retrieval_available:
            ans = Answer(
                question=question, rewritten_question=rewritten, refused=True,
                refuse_reason="检索服务不可用",
            )
            self._log_qa(question, rewritten, ans, user, session_id, kb_ids or [])
            return ans

        allowed = self._visible_document_ids(user, kb_ids)
        if not allowed:
            ans = Answer(
                question=question, rewritten_question=rewritten, refused=True,
                refuse_reason="无可见知识库或无已发布内容",
                recommendations=self._recommend(rewritten),
            )
            self._log_qa(question, rewritten, ans, user, session_id, kb_ids or [])
            self._sessions[session_id].append(question)
            return ans

        results = self.retriever.search(rewritten, allowed)
        if not results:
            ans = Answer(
                question=question, rewritten_question=rewritten, refused=True,
                refuse_reason="当前知识库未找到相关依据",
                recommendations=self._recommend(rewritten),
            )
            self._log_qa(question, rewritten, ans, user, session_id, kb_ids or [])
            self._sessions[session_id].append(question)
            return ans

        top_score = results[0][1]
        if top_score < config.REFUSE_SCORE_THRESHOLD:
            ans = Answer(
                question=question, rewritten_question=rewritten, refused=True,
                refuse_reason="置信度不足，拒绝作答",
                recommendations=self._recommend(rewritten),
                scores=[s for _, s in results],
            )
            self._log_qa(question, rewritten, ans, user, session_id, kb_ids or [])
            self._sessions[session_id].append(question)
            return ans

        entries = [self._to_entry(chunk, score) for chunk, score in results]
        gen: GenerationResult = self.generator.generate(rewritten, entries, config.REFUSE_SCORE_THRESHOLD)

        if gen.refused:
            ans = Answer(
                question=question, rewritten_question=rewritten, refused=True,
                refuse_reason=gen.refuse_reason,
                recommendations=self._recommend(rewritten),
                scores=[s for _, s in results],
            )
        else:
            visible_kb_ids = [kb.id for kb in self._visible_kbs(user, kb_ids)]
            ans = Answer(
                question=question, answer=gen.answer, citations=gen.citations,
                rewritten_question=rewritten, kb_ids=visible_kb_ids,
                scores=[s for _, s in results],
            )

        self._log_qa(question, rewritten, ans, user, session_id, kb_ids or [])
        self._sessions[session_id].append(question)
        return ans

    def _to_entry(self, chunk: Chunk, score: float) -> ContextEntry:
        parent = self.storage.get_chunk(chunk.parent_id) if chunk.parent_id else chunk
        parent = parent or chunk
        doc = self.storage.get_document(chunk.document_id)
        return ContextEntry(
            chunk=chunk, parent=parent,
            document_name=doc.name if doc else "", score=score,
        )

    def _log_qa(
        self, question: str, rewritten: str, ans: Answer,
        user: User | None, session_id: str, kb_ids: Sequence[str],
    ) -> None:
        rec = QARecord(
            question=question, answer=ans.answer,
            citations=[c.__dict__ for c in ans.citations],
            kb_ids=list(kb_ids or ans.kb_ids),
            user_id=user.user_id if user else "",
            session_id=session_id, refused=ans.refused,
            rewritten_question=rewritten,
        )
        self.storage.add_qa_record(rec)

    def _recommend(self, question: str) -> list[str]:
        cands = [r.question for r in self.storage.list_qa_records(200)]
        cands += [e.question for e in self.storage.list_eval_items()]
        seen: set[str] = set()
        scored: list[tuple[float, str]] = []
        from .generation import _overlap
        for c in cands:
            if c in seen or not c.strip():
                continue
            seen.add(c)
            s = _overlap(question, c)
            if s > 0:
                scored.append((s, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[: config.RECOMMEND_NUM]]

    # ------------------------------------------------------------------ #
    # 运营与评测
    # ------------------------------------------------------------------ #
    def record_feedback(self, qa_id: str, feedback: str, reason: str = "") -> None:
        self.storage.update_feedback(qa_id, feedback, reason)

    def mark_knowledge_gap(self, qa_id: str) -> str:
        rec = self.storage.get_qa_record(qa_id)
        if not rec:
            raise ValueError(f"问答记录不存在：{qa_id}")
        item = EvalItem(question=rec.question, expected_answer="", label="gap")
        self.storage.add_eval_item(item)
        return item.id

    def add_eval_item(self, question: str, expected_answer: str = "", label: str = "seed") -> str:
        item = EvalItem(question=question, expected_answer=expected_answer, label=label)
        self.storage.add_eval_item(item)
        return item.id

    def list_eval_items(self) -> list[EvalItem]:
        return self.storage.list_eval_items()

    def list_qa_records(self, limit: int = 1000) -> list[QARecord]:
        return self.storage.list_qa_records(limit)

    def run_evaluation(self, user: User | None = None) -> dict:
        from .ops import compute_metrics
        items = self.storage.list_eval_items()
        answers = [self.ask(item.question, user=user) for item in items]
        metrics = compute_metrics(items, answers)
        self.storage.add_eval_run(metrics)
        return metrics

    def list_eval_runs(self) -> list[dict]:
        return self.storage.list_eval_runs()

    def publish_with_regression_check(
        self, doc_id: str, kb_id: str, tolerance: float = 0.05
    ) -> bool:
        """发布前跑评测回归，关键指标劣化则阻断发布并回滚。返回是否发布成功。"""
        from .ops import should_block_publish

        baseline = self.run_evaluation()
        self.publish(doc_id, kb_id)
        after = self.run_evaluation()
        if should_block_publish(baseline, after, tolerance):
            self.unpublish(doc_id, kb_id)
            return False
        return True
