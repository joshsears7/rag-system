"""Health checks for the RAG system, run daily by ~/stockbot/tools/auditor.py.

Read-only apart from a once-a-day live query of the public demo (state in
data/live_probe.json). Prints a JSON list of {"sev", "where", "msg"}. The system runs on demand, so
this guards its stored state rather than a daily output.
"""

import datetime as dt
import json
import os
import sqlite3
import subprocess
import sys
import urllib.request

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
        orphans = [
            d for d in os.listdir(store) if os.path.isdir(os.path.join(store, d)) and d not in segs
        ]
        if orphans:
            add(
                "info",
                "vector store",
                f"{len(orphans)} index folder(s) from deleted collections (safe to remove)",
            )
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
        add(
            "med",
            "audit log",
            f"{leaked} test entries written to the real audit log this week (test isolation broke)",
        )

# Public demo: a page that loads and a Space marked RUNNING said nothing for months while
# every query failed on a rejected API key. Once a day, ask it a real question.
probe_state = os.path.join(ROOT, "data", "live_probe.json")
try:
    with open(probe_state) as f:
        state = json.load(f)
except (OSError, ValueError):
    state = {}
now = dt.datetime.now().timestamp()
if now - state.get("last_run", 0) > 20 * 3600:
    try:
        req = urllib.request.Request(
            "https://huggingface.co/api/spaces/joshsears/rag-system",
            headers={"User-Agent": "watchdog"},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            stage = json.load(r).get("runtime", {}).get("stage", "?")
    except Exception as e:
        stage = f"unknown ({type(e).__name__})"
    if "ERROR" in stage:
        result = {"ok": False, "detail": f"Space stage {stage}"}
    else:
        try:
            r = subprocess.run(
                [sys.executable, os.path.join(ROOT, "scripts", "live_probe.py")],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=240,
            )
            result = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception as e:
            result = {"ok": False, "detail": f"probe did not finish: {type(e).__name__}"}
    state["last_run"] = now
    state["last_result"] = result
    if result.get("ok"):
        state["last_ok"] = now
    try:
        os.makedirs(os.path.dirname(probe_state), exist_ok=True)
        with open(probe_state, "w") as f:
            json.dump(state, f)
    except OSError:
        pass
result = state.get("last_result")
if result and not result.get("ok"):
    add("HIGH", "live demo", f"public demo failing a real question: {result.get('detail')}")

print(json.dumps(out))
