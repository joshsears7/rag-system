"""Ask the public Hugging Face demo a question in a real browser and judge the answer.

Liveness checks (HTTP 200, Space stage RUNNING) stayed green for months while every query
failed with a rejected API key, so this checks the answer itself.

Usage: python scripts/live_probe.py   -> prints JSON {"ok": bool, "detail": str}
"""

from __future__ import annotations

import json
import os
import sys
import time

URL = os.getenv("RAG_PROBE_URL", "https://joshsears-rag-system.hf.space/")
QUESTION = "What is HyDE in RAG systems?"
EXPECT = ("hypothetical",)
RETIRING_FROM = 1801440000  # 2027-02-01 UTC
FAIL_MARKERS = ("Query failed", "don't have enough context", "sufficient context")


def probe(timeout_s: int = 200) -> dict:
    from playwright.sync_api import sync_playwright

    deadline = time.time() + timeout_s
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            page.goto(URL, timeout=90_000)
            page.get_by_text("Ask Your Documents").wait_for(timeout=120_000)
            box = page.get_by_placeholder("Ask anything about your ingested documents…")
            box.fill(QUESTION)
            box.press("Tab")
            page.get_by_role("button", name="Ask", exact=True).click()
            time.sleep(3)
            while page.locator('[data-testid="stSpinner"]').count() and time.time() < deadline:
                time.sleep(2)
            # After a Space restart the answer streams in after the spinner clears: wait for
            # the expected text or a failure marker instead of reading a half-rendered page.
            while time.time() < deadline:
                main = page.locator('[data-testid="stMain"]').inner_text()
                low_main = main.lower()
                if any(e in low_main for e in EXPECT) or any(
                    m.lower() in low_main for m in FAIL_MARKERS
                ):
                    break
                time.sleep(3)
            time.sleep(2)
            main = page.locator('[data-testid="stMain"]').inner_text()
            sidebar = page.locator('[data-testid="stSidebar"]').inner_text()
        finally:
            browser.close()
    answer = main[main.find("Answer") :][:1500] if "Answer" in main else main[-1500:]
    low = answer.lower()
    bad = next((m for m in FAIL_MARKERS if m.lower() in low), None)
    if bad:
        line = next((ln for ln in answer.splitlines() if bad.lower() in ln.lower()), bad)
        return {"ok": False, "detail": line.strip()[:200]}
    # Anthropic retires claude-sonnet-4-6 no sooner than 2027-02-17; a Space variable could
    # still pin it after the code default moved to claude-sonnet-5-6.
    if "claude-sonnet-4-6" in sidebar and time.time() >= RETIRING_FROM:
        return {
            "ok": False,
            "detail": "demo still runs claude-sonnet-4-6 (retiring): set CLAUDE_MODEL=claude-sonnet-5-6 in the Space settings",
        }
    if "<div" in main or "</div>" in main:
        return {"ok": False, "detail": "raw HTML visible on the page (a card failed to render)"}
    if not any(e in low for e in EXPECT):
        return {"ok": False, "detail": f"answer lacks {EXPECT}: {answer[:150]!r}"}
    return {"ok": True, "detail": "answered correctly"}


if __name__ == "__main__":
    # One retry, only for a page that never finished: a Space container swap mid-query
    # freezes the page. A shown error (bad key, Query failed, abstain) fails at once.
    for attempt in (1, 2):
        try:
            result = probe()
        except Exception as e:
            result = {"ok": False, "detail": f"probe error: {type(e).__name__}: {str(e)[:150]}"}
        if result["ok"] or not result["detail"].startswith(("answer lacks", "probe error")):
            break
        if attempt == 1:
            time.sleep(60)
    if result["ok"] and attempt == 2:
        result["detail"] += " (on retry)"
    print(json.dumps(result))
    sys.exit(0 if result["ok"] else 1)
