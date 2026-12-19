"""链路追踪与 bad case 台账：trace_id 贯穿一次问答，拒答/点踩自动入台账并给出原因码。"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS trace (
    trace_id        TEXT PRIMARY KEY,
    session_id      TEXT,
    query           TEXT,
    resolved_query  TEXT,
    route           TEXT,
    route_confidence REAL,
    route_method    TEXT,
    chunk_ids       TEXT,
    scores          TEXT,
    answer          TEXT,
    citations       TEXT,
    reject_reason   TEXT,
    latency_ms      INTEGER,
    top1_score      REAL,
    generation_mode TEXT,
    index_version   TEXT,
    asset_versions  TEXT,
    created_at      TEXT
);
CREATE TABLE IF NOT EXISTS feedback (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id   TEXT,
    value      TEXT,
    comment    TEXT,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS badcase (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id    TEXT,
    reason_code TEXT,
    detail      TEXT,
    status      TEXT DEFAULT 'open',
    created_at  TEXT
);
CREATE INDEX IF NOT EXISTS idx_trace_created ON trace (created_at);
CREATE INDEX IF NOT EXISTS idx_feedback_trace ON feedback (trace_id);
"""

REASON_CODES = {
    "knowledge_gap": "库里没有权威知识",
    "recall_miss": "库里有但没召回",
    "generation_wrong": "召回了但答案错",
    "route_wrong": "四路分流选错",
    "slot_wrong": "参数槽位抽错",
    "compliance_misjudge": "合规判别误判",
    "citation_wrong": "答案与引用对不上",
}


class TraceRepository:
    def __init__(self, path: Path) -> None:
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ---------- 写入 ----------
    def new_trace_id(self) -> str:
        return uuid.uuid4().hex

    def save_trace(self, payload: dict) -> str:
        payload.setdefault("trace_id", self.new_trace_id())
        payload.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))
        self.conn.execute(
            """INSERT OR REPLACE INTO trace
               (trace_id, session_id, query, resolved_query, route, route_confidence, route_method,
                chunk_ids, scores, answer, citations, reject_reason, latency_ms, top1_score,
                generation_mode, index_version, asset_versions, created_at)
               VALUES (:trace_id, :session_id, :query, :resolved_query, :route, :route_confidence, :route_method,
                       :chunk_ids, :scores, :answer, :citations, :reject_reason, :latency_ms, :top1_score,
                       :generation_mode, :index_version, :asset_versions, :created_at)""",
            payload,
        )
        self.conn.commit()
        return payload["trace_id"]

    def add_badcase(self, trace_id: str, reason_code: str, detail: str = "", status: str = "open") -> None:
        self.conn.execute(
            "INSERT INTO badcase (trace_id, reason_code, detail, status, created_at) VALUES (?, ?, ?, ?, ?)",
            (trace_id, reason_code, detail, status, datetime.now().isoformat(timespec="seconds")),
        )
        self.conn.commit()

    def add_feedback(self, trace_id: str, value: str, comment: str = "") -> dict:
        self.conn.execute(
            "INSERT INTO feedback (trace_id, value, comment, created_at) VALUES (?, ?, ?, ?)",
            (trace_id, value, comment, datetime.now().isoformat(timespec="seconds")),
        )
        self.conn.commit()
        trace = self.get_trace(trace_id)
        reason_code = ""
        if trace and value == "down":
            reason_code = self.attribute(trace, feedback="down")
            self.add_badcase(trace_id, reason_code, detail=f"用户点踩：{comment or '无补充说明'}")
        return {"trace_id": trace_id, "reason_code": reason_code}

    # ---------- 原因码归因 ----------
    @staticmethod
    def attribute(trace: dict, feedback: str = "") -> str:
        route = trace.get("route", "")
        reject_reason = trace.get("reject_reason") or ""
        chunks = trace.get("chunk_ids") or []
        top1 = float(trace.get("top1_score") or 0.0)
        answer = trace.get("answer") or ""
        citations = trace.get("citations") or []

        if route == "param" and reject_reason:
            return "slot_wrong"
        if route == "compliance" and feedback == "down":
            return "compliance_misjudge"
        if reject_reason:
            if not chunks:
                return "knowledge_gap"
            return "knowledge_gap" if top1 < 0.3 else "recall_miss"
        if answer and not citations and route == "doc":
            return "citation_wrong"
        if feedback == "down" and float(trace.get("route_confidence") or 1.0) < 0.6:
            return "route_wrong"
        return "generation_wrong"

    # ---------- 查询 ----------
    def get_trace(self, trace_id: str) -> dict | None:
        cursor = self.conn.execute("SELECT * FROM trace WHERE trace_id = ?", (trace_id,))
        row = cursor.fetchone()
        return self._decode(dict(row)) if row else None

    def list_traces(self, limit: int = 30, route: str = "", only_bad: bool = False) -> list[dict]:
        sql = "SELECT t.*, (SELECT value FROM feedback f WHERE f.trace_id = t.trace_id ORDER BY f.id DESC LIMIT 1) AS feedback FROM trace t"
        params: list = []
        clauses = []
        if route:
            clauses.append("t.route = ?")
            params.append(route)
        if only_bad:
            clauses.append("(t.reject_reason != '' OR EXISTS (SELECT 1 FROM feedback f2 WHERE f2.trace_id = t.trace_id AND f2.value='down'))")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY t.created_at DESC LIMIT ?"
        params.append(limit)
        cursor = self.conn.execute(sql, params)
        return [self._decode(dict(row)) for row in cursor.fetchall()]

    def stats(self) -> dict:
        total = self.conn.execute("SELECT COUNT(*) FROM trace").fetchone()[0]
        rejects = self.conn.execute("SELECT COUNT(*) FROM trace WHERE reject_reason != ''").fetchone()[0]
        downs = self.conn.execute("SELECT COUNT(*) FROM feedback WHERE value='down'").fetchone()[0]
        ups = self.conn.execute("SELECT COUNT(*) FROM feedback WHERE value='up'").fetchone()[0]
        badcases = self.conn.execute("SELECT reason_code, COUNT(*) AS total FROM badcase GROUP BY reason_code").fetchall()
        routes = self.conn.execute("SELECT route, COUNT(*) AS total FROM trace GROUP BY route").fetchall()
        return {
            "total": total,
            "rejects": rejects,
            "reject_rate": round(rejects / total, 4) if total else 0.0,
            "feedback_up": ups,
            "feedback_down": downs,
            "badcases": {row["reason_code"]: row["total"] for row in badcases},
            "routes": {row["route"]: row["total"] for row in routes},
        }

    @staticmethod
    def _decode(row: dict) -> dict:
        for key in ("chunk_ids", "scores", "citations"):
            raw = row.get(key)
            if raw:
                try:
                    row[key] = json.loads(raw)
                except json.JSONDecodeError:
                    row[key] = []
            else:
                row[key] = []
        return row
