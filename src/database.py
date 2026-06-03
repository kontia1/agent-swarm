"""Database module: SQLite persistence for swarm runs, tasks, and metrics."""

import sqlite3
import json
import time
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    task_description TEXT NOT NULL,
    status TEXT DEFAULT 'running',
    started_at REAL,
    completed_at REAL,
    config_snapshot TEXT,
    final_output TEXT,
    total_tokens INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS agent_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    agent_role TEXT,
    title TEXT,
    description TEXT,
    status TEXT DEFAULT 'pending',
    result TEXT,
    dependencies TEXT,
    priority INTEGER DEFAULT 0,
    created_at REAL,
    started_at REAL,
    completed_at REAL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS agent_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    agent_role TEXT,
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    total_tokens INTEGER DEFAULT 0,
    task_count INTEGER DEFAULT 0,
    error_count INTEGER DEFAULT 0,
    total_duration REAL DEFAULT 0,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    message_id TEXT,
    sender TEXT,
    receiver TEXT,
    content TEXT,
    timestamp REAL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_tasks_run ON agent_tasks(run_id);
CREATE INDEX IF NOT EXISTS idx_metrics_run ON agent_metrics(run_id);
CREATE INDEX IF NOT EXISTS idx_messages_run ON messages(run_id);
"""


class Database:
    """SQLite database for persisting swarm execution data."""

    def __init__(self, db_path: str = "swarm.db"):
        self.db_path = db_path
        self.conn: sqlite3.Connection | None = None

    def connect(self) -> None:
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def close(self) -> None:
        if self.conn:
            self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    # ---- Run management ----

    def create_run(self, run_id: str, task_description: str, config: dict | None = None) -> None:
        self.conn.execute(
            "INSERT INTO runs (run_id, task_description, status, started_at, config_snapshot) VALUES (?, ?, 'running', ?, ?)",
            (run_id, task_description, time.time(), json.dumps(config) if config else None),
        )
        self.conn.commit()

    def complete_run(self, run_id: str, final_output: str = "", total_tokens: int = 0) -> None:
        self.conn.execute(
            "UPDATE runs SET status='completed', completed_at=?, final_output=?, total_tokens=? WHERE run_id=?",
            (time.time(), final_output, total_tokens, run_id),
        )
        self.conn.commit()

    def fail_run(self, run_id: str, error: str = "") -> None:
        self.conn.execute(
            "UPDATE runs SET status='failed', completed_at=?, final_output=? WHERE run_id=?",
            (time.time(), error, run_id),
        )
        self.conn.commit()

    def get_runs(self, limit: int = 20) -> list[dict]:
        cursor = self.conn.execute(
            "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_run(self, run_id: str) -> dict | None:
        cursor = self.conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,))
        row = cursor.fetchone()
        return dict(row) if row else None

    # ---- Agent tasks ----

    def save_task(self, run_id: str, task: dict) -> None:
        self.conn.execute(
            """INSERT INTO agent_tasks
            (run_id, task_id, agent_id, agent_role, title, description, status,
             result, dependencies, priority, created_at, started_at, completed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id, task.get("task_id"), task.get("assigned_agent", ""),
                task.get("agent_role", ""), task.get("title", ""),
                task.get("description", ""), task.get("status", "pending"),
                json.dumps(task.get("result")) if task.get("result") else None,
                json.dumps(task.get("dependencies", [])),
                task.get("priority", 0),
                task.get("created_at"), task.get("started_at"), task.get("completed_at"),
            ),
        )
        self.conn.commit()

    def get_tasks_for_run(self, run_id: str) -> list[dict]:
        cursor = self.conn.execute(
            "SELECT * FROM agent_tasks WHERE run_id=? ORDER BY priority DESC, created_at",
            (run_id,),
        )
        rows = cursor.fetchall()
        result = []
        for row in rows:
            d = dict(row)
            if d.get("result"):
                d["result"] = json.loads(d["result"])
            if d.get("dependencies"):
                d["dependencies"] = json.loads(d["dependencies"])
            result.append(d)
        return result

    # ---- Agent metrics ----

    def save_metrics(self, run_id: str, agent_id: str, agent_role: str, metrics: dict) -> None:
        self.conn.execute(
            """INSERT INTO agent_metrics
            (run_id, agent_id, agent_role, prompt_tokens, completion_tokens,
             total_tokens, task_count, error_count, total_duration)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id, agent_id, agent_role,
                metrics.get("prompt_tokens", 0), metrics.get("completion_tokens", 0),
                metrics.get("total_tokens", 0), metrics.get("task_count", 0),
                metrics.get("error_count", 0), metrics.get("total_duration", 0),
            ),
        )
        self.conn.commit()

    def get_metrics_for_run(self, run_id: str) -> list[dict]:
        cursor = self.conn.execute(
            "SELECT * FROM agent_metrics WHERE run_id=?", (run_id,)
        )
        return [dict(row) for row in cursor.fetchall()]

    # ---- Messages ----

    def save_message(self, run_id: str, msg: dict) -> None:
        self.conn.execute(
            "INSERT INTO messages (run_id, message_id, sender, receiver, content, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, msg.get("message_id"), msg.get("sender"), msg.get("receiver"),
             msg.get("content"), msg.get("timestamp")),
        )
        self.conn.commit()

    def get_messages_for_run(self, run_id: str) -> list[dict]:
        cursor = self.conn.execute(
            "SELECT * FROM messages WHERE run_id=? ORDER BY timestamp", (run_id,)
        )
        return [dict(row) for row in cursor.fetchall()]

    # ---- History / search ----

    def search_runs(self, query: str, limit: int = 10) -> list[dict]:
        cursor = self.conn.execute(
            "SELECT * FROM runs WHERE task_description LIKE ? ORDER BY started_at DESC LIMIT ?",
            (f"%{query}%", limit),
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_token_summary(self, run_id: str | None = None) -> dict:
        """Get token usage summary, optionally filtered by run."""
        if run_id:
            cursor = self.conn.execute(
                "SELECT SUM(total_tokens) as total FROM agent_metrics WHERE run_id=?",
                (run_id,),
            )
        else:
            cursor = self.conn.execute("SELECT SUM(total_tokens) as total FROM agent_metrics")
        row = cursor.fetchone()
        total = row["total"] if row and row["total"] else 0

        if run_id:
            cursor = self.conn.execute(
                """SELECT agent_role, SUM(prompt_tokens) as prompt, SUM(completion_tokens) as completion,
                   SUM(total_tokens) as total FROM agent_metrics WHERE run_id=? GROUP BY agent_role""",
                (run_id,),
            )
        else:
            cursor = self.conn.execute(
                """SELECT agent_role, SUM(prompt_tokens) as prompt, SUM(completion_tokens) as completion,
                   SUM(total_tokens) as total FROM agent_metrics GROUP BY agent_role"""
            )
        by_agent = {row["agent_role"]: dict(row) for row in cursor.fetchall()}
        return {"total_tokens": total, "by_agent": by_agent}
