"""Evidence ledger: stores every run, its sources, claims and audits in SQLite.

This is the single record of what the system knew, claimed and checked for each answer.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from app.schemas import RunResult

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "ledger.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    passed INTEGER NOT NULL,
    revisions INTEGER NOT NULL,
    confidence REAL,
    cost_usd REAL,
    latency_s REAL,
    result_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evidence (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    eid TEXT NOT NULL,
    title TEXT,
    url TEXT,
    content TEXT
);
CREATE TABLE IF NOT EXISTS claims (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    idx INTEGER NOT NULL,
    text TEXT NOT NULL,
    status TEXT NOT NULL,
    evidence_ids TEXT
);
CREATE TABLE IF NOT EXISTS audits (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    round INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    summary TEXT,
    issues_json TEXT
);
"""


class Ledger:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    def save(self, result: RunResult) -> int:
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO runs (created_at, question, answer, passed, revisions, confidence,"
                " cost_usd, latency_s, result_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), result.question, result.final.answer,
                 int(result.passed), result.revisions, result.final.confidence,
                 result.cost_usd, result.latency_s, result.model_dump_json()),
            )
            run_id = cur.lastrowid
            con.executemany(
                "INSERT INTO evidence VALUES (?, ?, ?, ?, ?)",
                [(run_id, e.id, e.title, e.url, e.content) for e in result.evidence],
            )
            con.executemany(
                "INSERT INTO claims VALUES (?, ?, ?, ?, ?)",
                [(run_id, i, c.text, c.status, json.dumps(c.evidence_ids))
                 for i, c in enumerate(result.final.claims)],
            )
            con.executemany(
                "INSERT INTO audits VALUES (?, ?, ?, ?, ?)",
                [(run_id, n, a.verdict, a.summary, json.dumps([i.model_dump() for i in a.issues]))
                 for n, a in enumerate(result.audits, 1)],
            )
        return run_id

    def recent(self, limit: int = 20) -> list[dict]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT id, created_at, question, passed, revisions, cost_usd, latency_s"
                " FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get(self, run_id: int) -> RunResult | None:
        with self._connect() as con:
            row = con.execute("SELECT id, result_json FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return RunResult.model_validate_json(row["result_json"]).model_copy(update={"run_id": row["id"]})
