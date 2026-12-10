"""SQLite audit trail for requests and escalation events."""
from __future__ import annotations
import sqlite3
import uuid
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path(__import__("os").getenv("AUTOPILOT_DB_PATH", str(Path(__file__).with_name("llm_observability.db"))))

REQUEST_COLUMNS = {
    "request_id": "TEXT",
    "request_type": "TEXT",
    "final_model": "TEXT",
    "cost": "REAL",
    "input_tokens": "INTEGER",
    "output_tokens": "INTEGER",
    "latency_ms": "REAL",
    "quality_score": "REAL",
    "escalated": "INTEGER DEFAULT 0",
    "verification_passed": "INTEGER",
    "verification_reason": "TEXT",
    "verification_status": "TEXT",
}

def _connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT,
            timestamp TEXT NOT NULL,
            prompt_hash TEXT NOT NULL,
            complexity_tier TEXT,
            routed_model TEXT,
            final_model TEXT,
            request_type TEXT,
            cost REAL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            latency_ms REAL,
            quality_score REAL,
            escalated INTEGER DEFAULT 0,
            verification_passed INTEGER,
            verification_reason TEXT,
            verification_status TEXT
        )""")
        # Upgrade older databases safely; CREATE TABLE IF NOT EXISTS is not a migration.
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(requests)")}
        for name, sql_type in REQUEST_COLUMNS.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE requests ADD COLUMN {name} {sql_type}")
        conn.execute("""
        CREATE TABLE IF NOT EXISTS escalations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            request_id TEXT,
            prompt_hash TEXT NOT NULL,
            complexity_tier TEXT,
            original_model TEXT,
            escalated_model TEXT,
            cost_delta REAL,
            quality_gap REAL,
            original_cost REAL,
            escalated_cost REAL
        )""")
        escalation_cols = {row["name"] for row in conn.execute("PRAGMA table_info(escalations)")}
        if "request_id" not in escalation_cols:
            conn.execute("ALTER TABLE escalations ADD COLUMN request_id TEXT")
        conn.commit()

def log_request(**kwargs):
    init_db()
    values = {
        "request_id": kwargs.pop("request_id", str(uuid.uuid4())),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **kwargs,
    }
    columns = [
        "request_id", "timestamp", "prompt_hash", "complexity_tier",
        "routed_model", "final_model", "request_type", "cost",
        "input_tokens", "output_tokens", "latency_ms", "quality_score",
        "escalated", "verification_passed", "verification_reason",
        "verification_status",
    ]
    with _connect() as conn:
        conn.execute(
            f"INSERT INTO requests ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
            [values.get(c) for c in columns],
        )
        conn.commit()

def log_escalation(**kwargs):
    init_db()
    values = {"timestamp": datetime.now(timezone.utc).isoformat(), **kwargs}
    columns = [
        "timestamp", "request_id", "prompt_hash", "complexity_tier",
        "original_model", "escalated_model", "cost_delta", "quality_gap",
        "original_cost", "escalated_cost",
    ]
    with _connect() as conn:
        conn.execute(
            f"INSERT INTO escalations ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
            [values.get(c) for c in columns],
        )
        conn.commit()

def load_requests():
    init_db()
    with _connect() as conn:
        return conn.execute("SELECT * FROM requests ORDER BY timestamp DESC").fetchall()

def load_escalations():
    init_db()
    with _connect() as conn:
        return conn.execute("SELECT * FROM escalations ORDER BY timestamp DESC").fetchall()
