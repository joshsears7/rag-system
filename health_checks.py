"""Health checks for the RAG system, run daily by ~/stockbot/tools/auditor.py.

Read-only. Prints a JSON list of {"sev", "where", "msg"}. The system runs on demand, so
this guards its stored state rather than a daily output.
"""

import datetime as dt
import json
import os
import sqlite3

ROOT = os.path.dirname(os.path.abspath(__file__))
out = []


def add(sev, where, msg):
    out.append({"sev": sev, "where": where, "msg": msg})


store = os.path.join(ROOT, "data", "chroma_db")
db = os.path.join(store, "chroma.sqlite3")
if not os.path.exists(db):
    add("HIGH", "vector store", f"missing: {db}")
else:
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        con.execute("pragma quick_check").fetchone()
        n = con.execute("select count(*) from embeddings").fetchone()[0]
        segs = {s for (s,) in con.execute("select id from segments")}
        con.close()
        if n == 0:
            add("med", "vector store", "0 documents indexed")
        orphans = [d for d in os.listdir(store) if os.path.isdir(os.path.join(store, d)) and d not in segs]
        if orphans:
            add("info", "vector store", f"{len(orphans)} index folder(s) from deleted collections (safe to remove)")
    except sqlite3.Error as e:
        add("HIGH", "vector store", f"unreadable: {e}")

# Tests once wrote here (176 of 177 entries by 2026-12-28); conftest isolates them now.
log = os.path.join(ROOT, "data", "audit_log.jsonl")
if os.path.exists(log):
    week = (dt.datetime.now(dt.UTC) - dt.timedelta(days=7)).isoformat()
    leaked = 0
    with open(log) as f:
        for ln in f:
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if e.get("timestamp", "") >= week and e.get("collection") in ("test", "eval_test"):
                leaked += 1
    if leaked:
        add("med", "audit log", f"{leaked} test entries written to the real audit log this week (test isolation broke)")

print(json.dumps(out))
