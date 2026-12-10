"""SQLite-backed durable verification queue shared by API and worker containers."""
import json, os, sqlite3
from pathlib import Path

DB = Path(os.getenv("AUTOPILOT_QUEUE_DB", str(Path(__file__).resolve().parents[1] / "data" / "autopilot_queue.db")))

def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB, timeout=30)
    c.row_factory = sqlite3.Row
    return c

def init_queue():
    with connect() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("CREATE TABLE IF NOT EXISTS verification_jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0, created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT DEFAULT CURRENT_TIMESTAMP, error TEXT)")

def enqueue_verification(payload):
    init_queue()
    with connect() as c:
        c.execute("INSERT INTO verification_jobs(payload,status) VALUES (?, 'queued')", (json.dumps(payload),))

def claim_job():
    init_queue()
    with connect() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT id,payload FROM verification_jobs WHERE status='queued' ORDER BY id LIMIT 1").fetchone()
        if row:
            c.execute("UPDATE verification_jobs SET status='processing', attempts=attempts+1, updated_at=CURRENT_TIMESTAMP WHERE id=?", (row['id'],))
        c.commit()
        return dict(row) if row else None

def finish_job(job_id, error=None):
    with connect() as c:
        c.execute("UPDATE verification_jobs SET status=?, error=?, updated_at=CURRENT_TIMESTAMP WHERE id=?", ('failed' if error else 'done', error, job_id))
