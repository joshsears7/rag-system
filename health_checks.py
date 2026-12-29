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

# ── Registry / framework contract ─────────────────────────────────────────────
# Fast, read-only checks run here so the daily auditor catches unregistered files
# and broken hub wiring without running the full test suite.
try:
    import sys

    sys.path.insert(0, ROOT)
    import registry

    # Every .py not in tests/, hf_space/, backups/, __pycache__ should be listed.
    _infra = {"conftest.py", "core/__init__.py", "utils/__init__.py"}
    _listed = set(registry.all_listed())
    _skip_dirs = {"tests", "hf_space", "backups", "__pycache__"}
    _py_files = []
    for _root, _dirs, _files in os.walk(ROOT):
        _dirs[:] = [d for d in _dirs if d not in _skip_dirs]
        for _f in _files:
            if _f.endswith(".py"):
                _rel = os.path.relpath(os.path.join(_root, _f), ROOT)
                if _rel not in _infra:
                    _py_files.append(_rel)
    _unregistered = set(_py_files) - _listed
    _missing = _listed - set(_py_files) - set(registry.DORMANT)
    if _unregistered:
        add(
            "HIGH",
            "registry",
            f"unregistered modules (add to registry.py): {sorted(_unregistered)}",
        )
    if _missing:
        add("med", "registry", f"registry lists files that don't exist: {sorted(_missing)}")

    # Hub kinds: check for recent postings and flag degraded eval quality.
    # Uses knowledge_hub.get / knowledge_hub.list_kind so the TTL logic is shared.
    try:
        import knowledge_hub

        # eval_summary: flag degraded faithfulness or recall per collection.
        for _eval in knowledge_hub.list_kind("eval_summary"):
            _col = _eval.get("collection", "?")
            if _eval.get("mean_faithfulness", 5.0) < 2.0:
                add(
                    "HIGH",
                    "eval_summary",
                    f"collection '{_col}': faithfulness {_eval['mean_faithfulness']:.1f}/5 "
                    f"(threshold 2.0) — re-run eval to confirm",
                )
            if _eval.get("mean_recall_at_k", 1.0) < 0.5:
                add(
                    "med",
                    "eval_summary",
                    f"collection '{_col}': recall@k {_eval['mean_recall_at_k']:.2f} "
                    f"(threshold 0.50)",
                )

        # collection_stats: flag empty collections.
        for _stat in knowledge_hub.list_kind("collection_stats"):
            if _stat.get("document_count", 1) == 0:
                add(
                    "med",
                    "collection_stats",
                    f"collection '{_stat.get('collection', '?')}' has 0 chunks",
                )

        # sufficiency_verdict: flag sustained abstention rate (>50% over last 20 verdicts).
        _verdicts = knowledge_hub.list_kind("sufficiency_verdict")
        # list_kind returns all non-expired entries; take the 20 most recent by sort
        _verdicts_sorted = sorted(_verdicts, key=lambda v: v.get("collection", ""), reverse=True)[
            :20
        ]
        if len(_verdicts_sorted) >= 10:
            _abstains = sum(1 for v in _verdicts_sorted if v.get("recommendation") == "abstain")
            if _abstains / len(_verdicts_sorted) > 0.5:
                add(
                    "med",
                    "sufficiency_verdict",
                    f"high abstention rate: {_abstains}/{len(_verdicts_sorted)} recent queries "
                    f"had insufficient context",
                )
    except Exception as _hub_err:
        add("info", "knowledge_hub", f"hub checks skipped: {_hub_err}")

except Exception as _reg_err:
    add("med", "registry", f"registry checks failed: {_reg_err}")

# The GitHub copy of the probe runs while the laptop sleeps, but GitHub silently disables
# schedules after 60 days with no repo activity.
try:
    api = "https://api.github.com/repos/joshsears7/rag-system/actions/workflows/live-probe.yml"
    req = urllib.request.Request(api, headers={"User-Agent": "watchdog"})
    with urllib.request.urlopen(req, timeout=20) as r:
        wf_state = json.load(r).get("state", "?")
    if wf_state != "active":
        add(
            "HIGH",
            "live demo",
            f"GitHub daily probe is {wf_state}: re-enable it in the repo's Actions tab",
        )
    req = urllib.request.Request(
        api + "/runs?per_page=1&status=completed", headers={"User-Agent": "watchdog"}
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        runs = json.load(r).get("workflow_runs", [])
    if runs and runs[0].get("conclusion") != "success":
        add(
            "HIGH",
            "live demo",
            f"GitHub daily probe last run: {runs[0].get('conclusion')} ({runs[0].get('html_url')})",
        )
except Exception as e:
    add("med", "live demo", f"could not read GitHub probe status: {type(e).__name__}")

print(json.dumps(out))
