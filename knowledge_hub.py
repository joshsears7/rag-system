"""Shared per-collection / per-query memory for the RAG system.

Techniques that compute something others could use post it here; consumers
read it without re-computing or re-querying. Three kinds are wired today:

  sufficiency_verdict  — generation → feedback / health_checks
  eval_summary         — evaluation → health_checks
  collection_stats     — ingestion  → router / health_checks

The hub is SQLite-backed at data/knowledge_hub.db. It is a cache, not a
source of truth — every entry can be re-derived from the system itself.
TTL (from registry.HUB_KINDS) is enforced at read time; expired entries
are silently dropped. All calls are non-fatal (a hub outage must never
break a query).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / "data" / "knowledge_hub.db"


def _db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(
        """CREATE TABLE IF NOT EXISTS hub (
            kind      TEXT NOT NULL,
            key       TEXT NOT NULL,
            value     TEXT NOT NULL,
            posted_by TEXT NOT NULL,
            posted_at TEXT NOT NULL,
            PRIMARY KEY (kind, key)
        )"""
    )
    return con


def post(kind: str, key: str, data: dict, *, posted_by: str) -> None:
    """Upsert data for kind+key; a no-op (with a warning) if the DB is unavailable."""
    import registry

    if kind not in registry.HUB_KINDS:
        raise KeyError(f"unregistered hub kind {kind!r}: add it to registry.HUB_KINDS first")
    now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    try:
        with _db() as con:
            con.execute(
                "INSERT OR REPLACE INTO hub VALUES (?,?,?,?,?)",
                (kind, key, json.dumps(data), posted_by, now),
            )
    except sqlite3.Error as e:
        logger.warning("knowledge_hub.post failed (non-fatal): %s", e)


def get(kind: str, key: str) -> dict | None:
    """Return the most recent entry for kind+key within its TTL, or None if absent/expired."""
    import registry

    spec = registry.HUB_KINDS.get(kind)
    if spec is None:
        raise KeyError(f"unregistered hub kind {kind!r}")
    cutoff = (dt.datetime.now(dt.UTC) - dt.timedelta(hours=spec["ttl_hours"])).isoformat(
        timespec="seconds"
    )
    try:
        with _db() as con:
            row = con.execute(
                "SELECT value FROM hub WHERE kind=? AND key=? AND posted_at>=?",
                (kind, key, cutoff),
            ).fetchone()
        return json.loads(row[0]) if row else None
    except sqlite3.Error as e:
        logger.warning("knowledge_hub.get failed (non-fatal): %s", e)
        return None


def list_kind(kind: str, *, key_prefix: str | None = None) -> list[dict]:
    """Return all non-expired entries for a kind, optionally filtered by key prefix."""
    import registry

    spec = registry.HUB_KINDS.get(kind)
    if spec is None:
        raise KeyError(f"unregistered hub kind {kind!r}")
    cutoff = (dt.datetime.now(dt.UTC) - dt.timedelta(hours=spec["ttl_hours"])).isoformat(
        timespec="seconds"
    )
    try:
        with _db() as con:
            if key_prefix:
                rows = con.execute(
                    "SELECT value FROM hub WHERE kind=? AND key LIKE ? AND posted_at>=?",
                    (kind, f"{key_prefix}%", cutoff),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT value FROM hub WHERE kind=? AND posted_at>=?",
                    (kind, cutoff),
                ).fetchall()
        return [json.loads(r[0]) for r in rows]
    except sqlite3.Error as e:
        logger.warning("knowledge_hub.list_kind failed (non-fatal): %s", e)
        return []


def heartbeats() -> dict:
    """{kind: {key: posted_at}} for all entries, including expired ones."""
    try:
        with _db() as con:
            rows = con.execute("SELECT kind, key, posted_at FROM hub ORDER BY kind, key").fetchall()
        out: dict = {}
        for kind, key, posted_at in rows:
            out.setdefault(kind, {})[key] = posted_at
        return out
    except sqlite3.Error:
        return {}
