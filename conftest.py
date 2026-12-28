"""
Pytest configuration and shared fixtures.

Pre-imports all core modules before any test runs to prevent
test-ordering bugs where patch("config.settings") runs before a module
is imported, causing the module to bind settings to the MagicMock permanently.
"""

from __future__ import annotations

import pytest

import core.generation  # noqa: F401

# Pre-import all modules that import `from config import settings` at module level.
# This ensures that `settings` in each module is bound to the real Settings object
# before any test patches config.settings.
import core.ingestion  # noqa: F401
import core.retrieval  # noqa: F401


@pytest.fixture(autouse=True)
def _isolate_audit_log(tmp_path, monkeypatch):
    # tests were appending to the real data/audit_log.jsonl (176 of 177 entries by 2026-12-28)
    import core.security

    monkeypatch.setattr(core.security, "AUDIT_LOG_PATH", tmp_path / "audit_log.jsonl")
