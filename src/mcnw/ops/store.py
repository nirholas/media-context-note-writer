"""SQLite state: seen posts, decisions, spend, submissions.

One file under ``writer.state_dir``. WAL mode, short transactions, safe to read from the
health server thread while the writer loop runs.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS seen_posts (
  post_id TEXT PRIMARY KEY,
  first_seen REAL NOT NULL,
  last_seen REAL NOT NULL,
  times_seen INTEGER NOT NULL DEFAULT 1,
  processed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  post_id TEXT NOT NULL,
  ts REAL NOT NULL,
  decision TEXT NOT NULL,
  reasons TEXT NOT NULL,
  note_text TEXT,
  outcome_json TEXT NOT NULL,
  cost_usd REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS spend (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  day TEXT NOT NULL,
  kind TEXT NOT NULL,
  post_id TEXT,
  usd REAL NOT NULL,
  detail TEXT
);
CREATE INDEX IF NOT EXISTS spend_day ON spend(day);
CREATE TABLE IF NOT EXISTS submissions (
  post_id TEXT PRIMARY KEY,
  ts REAL NOT NULL,
  mode TEXT NOT NULL,
  note_id TEXT,
  note_text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
  k TEXT PRIMARY KEY,
  v TEXT NOT NULL
);
"""


def utc_day(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=UTC).strftime("%Y-%m-%d")


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _exec(self, sql: str, args: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    # seen posts -------------------------------------------------------------
    def mark_seen(self, post_id: str) -> bool:
        """Record a fetched post. Returns True when the post is new."""
        now = time.time()
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO seen_posts(post_id, first_seen, last_seen) VALUES (?,?,?) "
                "ON CONFLICT(post_id) DO UPDATE SET last_seen=excluded.last_seen, "
                "times_seen=times_seen+1 RETURNING times_seen",
                (post_id, now, now),
            ).fetchone()
        return bool(cur and cur[0] == 1)

    def is_processed(self, post_id: str) -> bool:
        rows = self._exec("SELECT processed FROM seen_posts WHERE post_id=?", (post_id,))
        return bool(rows and rows[0][0])

    def bump_attempts(self, post_id: str) -> int:
        """Count processing attempts that ended in a retryable state."""
        key = f"attempts:{post_id}"
        n = int(self.get(key, 0)) + 1
        self.put(key, n)
        return n

    def mark_processed(self, post_id: str) -> None:
        self._exec("UPDATE seen_posts SET processed=1 WHERE post_id=?", (post_id,))

    # decisions --------------------------------------------------------------
    def record_decision(
        self,
        post_id: str,
        decision: str,
        reasons: list[str],
        note_text: str | None,
        outcome: dict[str, Any],
        cost_usd: float,
    ) -> None:
        self._exec(
            "INSERT INTO decisions(post_id, ts, decision, reasons, note_text, outcome_json, cost_usd) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                post_id,
                time.time(),
                decision,
                json.dumps(reasons),
                note_text,
                json.dumps(outcome, default=str),
                cost_usd,
            ),
        )

    def decision_counts(self, since_ts: float = 0.0) -> dict[str, int]:
        rows = self._exec("SELECT decision, COUNT(*) FROM decisions WHERE ts>=? GROUP BY decision", (since_ts,))
        return {str(r[0]): int(r[1]) for r in rows}

    def drafts(self, since_ts: float = 0.0) -> list[dict[str, Any]]:
        rows = self._exec(
            "SELECT post_id, ts, note_text, outcome_json FROM decisions WHERE decision='write' AND ts>=? ORDER BY ts",
            (since_ts,),
        )
        return [{"post_id": r[0], "ts": r[1], "note_text": r[2], "outcome": json.loads(r[3])} for r in rows]

    # spend ------------------------------------------------------------------
    def add_spend(self, kind: str, usd: float, post_id: str | None = None, detail: str = "") -> None:
        now = time.time()
        self._exec(
            "INSERT INTO spend(ts, day, kind, post_id, usd, detail) VALUES (?,?,?,?,?,?)",
            (now, utc_day(now), kind, post_id, float(usd), detail),
        )

    def spent_on(self, day: str | None = None) -> float:
        rows = self._exec("SELECT COALESCE(SUM(usd),0) FROM spend WHERE day=?", (day or utc_day(),))
        return float(rows[0][0])

    def spent_total(self) -> float:
        return float(self._exec("SELECT COALESCE(SUM(usd),0) FROM spend")[0][0])

    # submissions ------------------------------------------------------------
    def already_submitted(self, post_id: str) -> bool:
        return bool(self._exec("SELECT 1 FROM submissions WHERE post_id=?", (post_id,)))

    def claim_submission(self, post_id: str, mode: str, text: str) -> bool:
        """Atomically reserve a post for submission. False if any process already did:
        the row is written *before* the POST, so a crash or an unclear API error can never
        lead to a second note on the same post."""
        try:
            self._exec(
                "INSERT INTO submissions(post_id, ts, mode, note_id, note_text) VALUES (?,?,?,?,?)",
                (post_id, time.time(), f"pending:{mode}", None, text),
            )
        except sqlite3.IntegrityError:
            return False
        return True

    def record_submission(self, post_id: str, mode: str, note_id: str | None, text: str) -> None:
        self._exec(
            "INSERT OR REPLACE INTO submissions(post_id, ts, mode, note_id, note_text) VALUES (?,?,?,?,?)",
            (post_id, time.time(), mode, note_id, text),
        )

    # kv ---------------------------------------------------------------------
    def put(self, key: str, value: Any) -> None:
        self._exec("INSERT OR REPLACE INTO kv(k, v) VALUES (?,?)", (key, json.dumps(value, default=str)))

    def get(self, key: str, default: Any = None) -> Any:
        rows = self._exec("SELECT v FROM kv WHERE k=?", (key,))
        return json.loads(rows[0][0]) if rows else default
