"""SQLite audit log and dashboard queries."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path(__file__).with_name("llm_observability.db")


def _connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _connect() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            prompt_hash TEXT NOT NULL,
            complexity_tier TEXT,
            routed_model TEXT,
            cost REAL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            latency_ms REAL,
            quality_score REAL,
            escalated INTEGER DEFAULT 0,
            request_type TEXT,
            verification_passed INTEGER,
            verification_reason TEXT
        )
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS escalations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            prompt_hash TEXT NOT NULL,
            complexity_tier TEXT,
            original_model TEXT,
            escalated_model TEXT,
            cost_delta REAL,
            quality_gap REAL,
            original_cost REAL,
            escalated_cost REAL
        )
        """)
        conn.commit()


def log_request(**kwargs):
    init_db()
    values = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **kwargs,
    }
    columns = [
        "timestamp", "prompt_hash", "complexity_tier", "routed_model",
        "cost", "input_tokens", "output_tokens", "latency_ms", "quality_score", "escalated",
        "request_type", "verification_passed", "verification_reason",
    ]
    with _connect() as conn:
        conn.execute(
            f"INSERT INTO requests ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
            [values.get(c) for c in columns],
        )
        conn.commit()


def log_escalation(**kwargs):
    init_db()
    values = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **kwargs,
    }
    columns = [
        "timestamp", "prompt_hash", "complexity_tier", "original_model",
        "escalated_model", "cost_delta", "quality_gap",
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
        return conn.execute(
            "SELECT * FROM requests ORDER BY timestamp DESC"
        ).fetchall()


def load_escalations():
    init_db()
    with _connect() as conn:
        return conn.execute(
            "SELECT * FROM escalations ORDER BY timestamp DESC"
        ).fetchall()
