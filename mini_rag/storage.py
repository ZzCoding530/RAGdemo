"""SQLite 存储层：文档、知识库、文档-库关联、切块、问答记录、评测集、版本历史。"""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any, Iterable

from .models import (
    Chunk,
    Document,
    EvalItem,
    KnowledgeBase,
    QARecord,
    _now,
)


class Storage:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY, name TEXT, format TEXT, size_bytes INTEGER,
                sha256 TEXT, status TEXT, snapshot TEXT, version INTEGER,
                parse_error TEXT, created_at REAL, updated_at REAL
            );
            CREATE TABLE IF NOT EXISTS knowledge_bases (
                id TEXT PRIMARY KEY, name TEXT, description TEXT,
                allowed_departments TEXT, allowed_roles TEXT, created_at REAL
            );
            CREATE TABLE IF NOT EXISTS doc_kb (
                document_id TEXT, kb_id TEXT, status TEXT, published_at REAL,
                PRIMARY KEY (document_id, kb_id)
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY, document_id TEXT, parent_id TEXT, seq INTEGER,
                heading TEXT, section TEXT, page INTEGER, text TEXT,
                content_hash TEXT, embedding TEXT, created_at REAL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
            CREATE TABLE IF NOT EXISTS qa_records (
                id TEXT PRIMARY KEY, session_id TEXT, user_id TEXT, question TEXT,
                rewritten_question TEXT, answer TEXT, citations TEXT, kb_ids TEXT,
                refused INTEGER, feedback TEXT, feedback_reason TEXT, created_at REAL
            );
            CREATE TABLE IF NOT EXISTS eval_set (
                id TEXT PRIMARY KEY, question TEXT, expected_answer TEXT,
                label TEXT, created_at REAL
            );
            CREATE TABLE IF NOT EXISTS eval_runs (
                id TEXT PRIMARY KEY, run_at REAL, metrics TEXT
            );
            CREATE TABLE IF NOT EXISTS doc_versions (
                document_id TEXT, version INTEGER, sha256 TEXT, created_at REAL,
                PRIMARY KEY (document_id, version)
            );
            """
        )
        self.conn.commit()

    # ---- 文档 ----
    def upsert_document(self, doc: Document) -> None:
        self.conn.execute(
            """INSERT INTO documents (id,name,format,size_bytes,sha256,status,snapshot,
               version,parse_error,created_at,updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET name=excluded.name, status=excluded.status,
               snapshot=excluded.snapshot, version=excluded.version,
               parse_error=excluded.parse_error, updated_at=excluded.updated_at""",
            (doc.id, doc.name, doc.format, doc.size_bytes, doc.sha256, doc.status,
             doc.snapshot, doc.version, doc.parse_error, doc.created_at, doc.updated_at),
        )
        self.conn.commit()

    def get_document(self, doc_id: str) -> Document | None:
        row = self.conn.execute(
            "SELECT * FROM documents WHERE id=?", (doc_id,)
        ).fetchone()
        return self._doc_from_row(row) if row else None

    def get_document_by_sha(self, sha256: str) -> Document | None:
        row = self.conn.execute(
            "SELECT * FROM documents WHERE sha256=? ORDER BY created_at DESC LIMIT 1",
            (sha256,),
        ).fetchone()
        return self._doc_from_row(row) if row else None

    def list_documents(self) -> list[Document]:
        rows = self.conn.execute("SELECT * FROM documents ORDER BY created_at").fetchall()
        return [self._doc_from_row(r) for r in rows]

    def delete_document(self, doc_id: str) -> None:
        self.conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        self.conn.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
        self.conn.execute("DELETE FROM doc_kb WHERE document_id=?", (doc_id,))
        self.conn.execute("DELETE FROM doc_versions WHERE document_id=?", (doc_id,))
        self.conn.commit()

    @staticmethod
    def _doc_from_row(row: sqlite3.Row) -> Document:
        return Document(
            id=row["id"], name=row["name"], format=row["format"],
            size_bytes=row["size_bytes"], sha256=row["sha256"], status=row["status"],
            snapshot=row["snapshot"], version=row["version"],
            parse_error=row["parse_error"], created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ---- 知识库 ----
    def upsert_kb(self, kb: KnowledgeBase) -> None:
        self.conn.execute(
            """INSERT INTO knowledge_bases (id,name,description,allowed_departments,
               allowed_roles,created_at) VALUES (?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET name=excluded.name,
               description=excluded.description,
               allowed_departments=excluded.allowed_departments,
               allowed_roles=excluded.allowed_roles""",
            (kb.id, kb.name, kb.description, json.dumps(kb.allowed_departments),
             json.dumps(kb.allowed_roles), kb.created_at),
        )
        self.conn.commit()

    def get_kb(self, kb_id: str) -> KnowledgeBase | None:
        row = self.conn.execute(
            "SELECT * FROM knowledge_bases WHERE id=?", (kb_id,)
        ).fetchone()
        return self._kb_from_row(row) if row else None

    def list_kbs(self) -> list[KnowledgeBase]:
        rows = self.conn.execute(
            "SELECT * FROM knowledge_bases ORDER BY created_at").fetchall()
        return [self._kb_from_row(r) for r in rows]

    @staticmethod
    def _kb_from_row(row: sqlite3.Row) -> KnowledgeBase:
        return KnowledgeBase(
            id=row["id"], name=row["name"], description=row["description"],
            allowed_departments=json.loads(row["allowed_departments"] or "[]"),
            allowed_roles=json.loads(row["allowed_roles"] or "[]"),
            created_at=row["created_at"],
        )

    # ---- 文档-库关联 ----
    def set_doc_kb(self, document_id: str, kb_id: str, status: str) -> None:
        self.conn.execute(
            """INSERT INTO doc_kb (document_id,kb_id,status,published_at)
               VALUES (?,?,?,?) ON CONFLICT(document_id,kb_id)
               DO UPDATE SET status=excluded.status, published_at=excluded.published_at""",
            (document_id, kb_id, status, _now()),
        )
        self.conn.commit()

    def get_doc_kb_status(self, document_id: str, kb_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT status FROM doc_kb WHERE document_id=? AND kb_id=?",
            (document_id, kb_id),
        ).fetchone()
        return row["status"] if row else None

    def list_kb_documents(self, kb_id: str) -> list[tuple[str, str]]:
        """返回 (document_id, status)。"""
        rows = self.conn.execute(
            "SELECT document_id,status FROM doc_kb WHERE kb_id=?", (kb_id,)
        ).fetchall()
        return [(r["document_id"], r["status"]) for r in rows]

    def list_document_kbs(self, document_id: str) -> list[str]:
        rows = self.conn.execute(
            "SELECT kb_id FROM doc_kb WHERE document_id=?", (document_id,)
        ).fetchall()
        return [r["kb_id"] for r in rows]

    # ---- 切块 ----
    def upsert_chunks(self, chunks: Iterable[Chunk]) -> None:
        cur = self.conn.cursor()
        for c in chunks:
            cur.execute(
                """INSERT INTO chunks (id,document_id,parent_id,seq,heading,section,
                   page,text,content_hash,embedding,created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET parent_id=excluded.parent_id,
                   seq=excluded.seq, heading=excluded.heading, section=excluded.section,
                   page=excluded.page, text=excluded.text,
                   content_hash=excluded.content_hash, embedding=excluded.embedding""",
                (c.id, c.document_id, c.parent_id, c.seq, c.heading, c.section,
                 c.page, c.text, c.content_hash, json.dumps(c.embedding), c.created_at),
            )
        self.conn.commit()

    def list_chunks(self, document_id: str) -> list[Chunk]:
        rows = self.conn.execute(
            "SELECT * FROM chunks WHERE document_id=? ORDER BY seq", (document_id,)
        ).fetchall()
        return [self._chunk_from_row(r) for r in rows]

    def list_all_chunks(self) -> list[Chunk]:
        rows = self.conn.execute("SELECT * FROM chunks ORDER BY document_id, seq").fetchall()
        return [self._chunk_from_row(r) for r in rows]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        row = self.conn.execute("SELECT * FROM chunks WHERE id=?", (chunk_id,)).fetchone()
        return self._chunk_from_row(row) if row else None

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        self.conn.executemany("DELETE FROM chunks WHERE id=?", [(i,) for i in chunk_ids])
        self.conn.commit()

    @staticmethod
    def _chunk_from_row(row: sqlite3.Row) -> Chunk:
        return Chunk(
            id=row["id"], document_id=row["document_id"], parent_id=row["parent_id"],
            seq=row["seq"], heading=row["heading"], section=row["section"],
            page=row["page"], text=row["text"], content_hash=row["content_hash"],
            embedding=json.loads(row["embedding"] or "[]"), created_at=row["created_at"],
        )

    # ---- 问答记录 ----
    def add_qa_record(self, rec: QARecord) -> None:
        self.conn.execute(
            """INSERT INTO qa_records (id,session_id,user_id,question,rewritten_question,
               answer,citations,kb_ids,refused,feedback,feedback_reason,created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (rec.id, rec.session_id, rec.user_id, rec.question, rec.rewritten_question,
             rec.answer, json.dumps(rec.citations), json.dumps(rec.kb_ids),
             int(rec.refused), rec.feedback, rec.feedback_reason, rec.created_at),
        )
        self.conn.commit()

    def get_qa_record(self, qa_id: str) -> QARecord | None:
        row = self.conn.execute(
            "SELECT * FROM qa_records WHERE id=?", (qa_id,)
        ).fetchone()
        return self._qa_from_row(row) if row else None

    def list_qa_records(self, limit: int = 1000) -> list[QARecord]:
        rows = self.conn.execute(
            "SELECT * FROM qa_records ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._qa_from_row(r) for r in rows]

    def update_feedback(self, qa_id: str, feedback: str, reason: str = "") -> None:
        self.conn.execute(
            "UPDATE qa_records SET feedback=?, feedback_reason=? WHERE id=?",
            (feedback, reason, qa_id),
        )
        self.conn.commit()

    @staticmethod
    def _qa_from_row(row: sqlite3.Row) -> QARecord:
        return QARecord(
            id=row["id"], session_id=row["session_id"], user_id=row["user_id"],
            question=row["question"], rewritten_question=row["rewritten_question"],
            answer=row["answer"], citations=json.loads(row["citations"] or "[]"),
            kb_ids=json.loads(row["kb_ids"] or "[]"), refused=bool(row["refused"]),
            feedback=row["feedback"] or "", feedback_reason=row["feedback_reason"] or "",
            created_at=row["created_at"],
        )

    # ---- 评测集 ----
    def add_eval_item(self, item: EvalItem) -> None:
        self.conn.execute(
            "INSERT INTO eval_set (id,question,expected_answer,label,created_at) VALUES (?,?,?,?,?)",
            (item.id, item.question, item.expected_answer, item.label, item.created_at),
        )
        self.conn.commit()

    def list_eval_items(self) -> list[EvalItem]:
        rows = self.conn.execute("SELECT * FROM eval_set ORDER BY created_at").fetchall()
        return [self._eval_from_row(r) for r in rows]

    @staticmethod
    def _eval_from_row(row: sqlite3.Row) -> EvalItem:
        return EvalItem(
            id=row["id"], question=row["question"],
            expected_answer=row["expected_answer"], label=row["label"],
            created_at=row["created_at"],
        )

    # ---- 评测运行 ----
    def add_eval_run(self, metrics: dict[str, Any]) -> str:
        import uuid
        rid = uuid.uuid4().hex
        self.conn.execute(
            "INSERT INTO eval_runs (id,run_at,metrics) VALUES (?,?,?)",
            (rid, _now(), json.dumps(metrics)),
        )
        self.conn.commit()
        return rid

    def list_eval_runs(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM eval_runs ORDER BY run_at DESC").fetchall()
        return [{"id": r["id"], "run_at": r["run_at"],
                 "metrics": json.loads(r["metrics"])} for r in rows]

    # ---- 版本历史 ----
    def add_version(self, document_id: str, version: int, sha256: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO doc_versions (document_id,version,sha256,created_at) VALUES (?,?,?,?)",
            (document_id, version, sha256, _now()),
        )
        self.conn.commit()

    def get_latest_version(self, document_id: str) -> int:
        row = self.conn.execute(
            "SELECT MAX(version) v FROM doc_versions WHERE document_id=?", (document_id,)
        ).fetchone()
        return row["v"] or 0
