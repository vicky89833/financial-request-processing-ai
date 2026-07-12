import json
import sqlite3

from src.models import ProcessResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT, request_text TEXT,
    request_type TEXT, urgency TEXT, confidence REAL,
    sub_topic TEXT, reasoning TEXT,
    human_review INTEGER, reasons TEXT,
    branch TEXT, status TEXT, routing_target TEXT, sla TEXT,
    flags TEXT, draft_response TEXT
);
"""


def connect(path: str = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(_SCHEMA)
    conn.commit()


def log_result(conn: sqlite3.Connection, result: ProcessResult) -> int:
    c = result.classification
    cur = conn.execute(
        """INSERT INTO cases (
            ts, request_text, request_type, urgency, confidence, sub_topic,
            reasoning, human_review, reasons, branch, status, routing_target,
            sla, flags, draft_response
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            result.timestamp, result.request_text,
            c.request_type.value if c else "unknown",
            c.urgency.value if c else "unknown",
            c.confidence if c else 0.0,
            c.sub_topic if c else "",
            c.reasoning if c else "",
            1 if result.override.human_review else 0,
            json.dumps(result.override.reasons),
            result.actions.branch, result.actions.status,
            result.actions.routing_target, result.actions.sla,
            json.dumps(result.actions.flags), result.draft_response,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def fetch_all(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM cases ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def summary_counts(conn: sqlite3.Connection) -> dict:
    def _counts(column: str) -> dict:
        rows = conn.execute(
            f"SELECT {column} AS k, COUNT(*) AS n FROM cases GROUP BY {column}"
        ).fetchall()
        return {r["k"]: r["n"] for r in rows}

    return {"by_type": _counts("request_type"), "by_status": _counts("status")}
