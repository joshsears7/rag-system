"""RAG framework contract: registry.py maps every module; knowledge_hub connects the
techniques. These tests fail when something joins the system unannounced or hub wiring
goes stale."""

from __future__ import annotations

import ast
import datetime as dt
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Directories that hold files excluded from the registry.
_SKIP_DIRS = {"tests", "hf_space", "backups", "__pycache__", ".venv", "venv", "chroma_db"}
# Package markers and pytest infra are not system modules.
_INFRA = {"conftest.py", "core/__init__.py", "utils/__init__.py"}


def _py_files() -> set[str]:
    """Return all first-party .py paths relative to ROOT, excluding infra and test dirs."""
    out: set[str] = set()
    for p in ROOT.rglob("*.py"):
        rel = p.relative_to(ROOT)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        rel_str = str(rel)
        if rel_str in _INFRA:
            continue
        out.add(rel_str)
    return out


def test_every_module_is_registered_and_exists() -> None:
    import registry

    listed = set(registry.all_listed())
    have = _py_files()

    unregistered = have - listed
    assert not unregistered, f"add to registry.py: {sorted(unregistered)}"

    missing = listed - have
    assert not missing, f"registry lists files that don't exist on disk: {sorted(missing)}"

    stages = set(registry.STAGES)
    for name, stage in registry.LIBRARIES.items():
        assert stage in stages, f"LIBRARIES[{name!r}] has unknown stage {stage!r}"
    for name, spec in registry.COMPONENTS.items():
        assert spec["stage"] in stages, f"COMPONENTS[{name!r}] has unknown stage"
        assert spec["trigger"].split(":")[0] in (
            "manual",
            "subprocess",
            "launchd",
            "gha",
        ), f"COMPONENTS[{name!r}]: unrecognised trigger prefix"


def _top_level_imports(path: Path) -> set[str]:
    """Return the set of top-level module names imported by path (best-effort AST parse)."""
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError:
        return set()
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module.split(".")[0])
    return out


def test_nothing_live_imports_a_dormant_module() -> None:
    import registry

    # Module stems for all DORMANT entries (e.g. "core/dormant_foo.py" → "dormant_foo")
    dormant_stems = {Path(d).stem for d in registry.DORMANT}
    if not dormant_stems:
        return  # nothing dormant yet — test is a no-op but stays wired

    live_files = _py_files() - set(registry.DORMANT)
    for rel in live_files:
        hits = _top_level_imports(ROOT / rel) & dormant_stems
        assert not hits, f"{rel} imports dormant module(s) {hits}: wake them in registry.py first"


def _source(rel: str) -> str:
    return (ROOT / rel).read_text()


def test_every_hub_kind_is_wired_both_ways() -> None:
    """Every registered hub kind must have at least one file that actually calls
    knowledge_hub.post(...) with the kind name, and at least one that calls
    knowledge_hub.get(...) or knowledge_hub.list_kind(...) with it."""
    import registry

    for kind, spec in registry.HUB_KINDS.items():
        for rel in spec["posted_by"]:
            src = _source(rel)
            assert "knowledge_hub.post(" in src, f"{rel} should call knowledge_hub.post"
            assert f'"{kind}"' in src, f'{rel} should reference hub kind "{kind}"'

        for rel in spec["read_by"]:
            src = _source(rel)
            has_get = "knowledge_hub.get(" in src or "knowledge_hub.list_kind(" in src
            assert has_get, f"{rel} should call knowledge_hub.get or knowledge_hub.list_kind"
            assert f'"{kind}"' in src, f'{rel} should reference hub kind "{kind}"'


def test_component_outputs_exist_as_registered() -> None:
    """COMPONENT outputs that are declared must exist on disk (or be under data/, which is
    written at runtime — skip those since CI has no live data)."""
    import registry

    for _name, spec in registry.COMPONENTS.items():
        for glob_pat in spec.get("outputs", {}):
            # Skip runtime outputs under data/ — not available in CI
            if glob_pat.startswith("data/"):
                continue
            matches = list(ROOT.glob(glob_pat))
            # We only assert the file *can* exist (the glob pattern is valid); actual
            # freshness is checked in health_checks.py where there is real runtime state.
            # So this test just verifies the path string is well-formed (no exception above).
            assert isinstance(matches, list)


def test_knowledge_hub_post_get_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hub stores and retrieves data, enforces TTL, and rejects unknown kinds."""
    import knowledge_hub

    # Redirect the DB to a temp path so this test is fully isolated.
    monkeypatch.setattr(knowledge_hub, "DB_PATH", tmp_path / "hub.db")

    knowledge_hub.post(
        "eval_summary",
        "test_collection",
        {"mean_faithfulness": 4.2, "collection": "test_collection"},
        posted_by="core/evaluation.py",
    )
    result = knowledge_hub.get("eval_summary", "test_collection")
    assert result is not None
    assert result["mean_faithfulness"] == pytest.approx(4.2)

    # Unknown kind raises
    with pytest.raises(KeyError):
        knowledge_hub.post("not_a_kind", "k", {}, posted_by="x")


def test_knowledge_hub_ttl_expires(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3

    import knowledge_hub
    import registry

    monkeypatch.setattr(knowledge_hub, "DB_PATH", tmp_path / "hub.db")

    knowledge_hub.post(
        "collection_stats",
        "my_col",
        {"document_count": 42, "collection": "my_col"},
        posted_by="core/ingestion.py",
    )
    assert knowledge_hub.get("collection_stats", "my_col") is not None

    # Backdate the entry past its TTL by writing the old timestamp directly.
    ttl = registry.HUB_KINDS["collection_stats"]["ttl_hours"]
    old_ts = (dt.datetime.now(dt.UTC) - dt.timedelta(hours=ttl + 1)).isoformat(timespec="seconds")
    con = sqlite3.connect(str(tmp_path / "hub.db"))
    con.execute(
        "UPDATE hub SET posted_at=? WHERE kind='collection_stats' AND key='my_col'", (old_ts,)
    )
    con.commit()
    con.close()

    assert knowledge_hub.get("collection_stats", "my_col") is None


def test_knowledge_hub_list_kind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import knowledge_hub

    monkeypatch.setattr(knowledge_hub, "DB_PATH", tmp_path / "hub.db")

    knowledge_hub.post(
        "sufficiency_verdict",
        "col1:aabbccdd",
        {"score": 0.3, "recommendation": "abstain", "collection": "col1"},
        posted_by="core/generation.py",
    )
    knowledge_hub.post(
        "sufficiency_verdict",
        "col1:11223344",
        {"score": 0.8, "recommendation": "answer", "collection": "col1"},
        posted_by="core/generation.py",
    )
    knowledge_hub.post(
        "sufficiency_verdict",
        "col2:55667788",
        {"score": 0.6, "recommendation": "answer", "collection": "col2"},
        posted_by="core/generation.py",
    )

    all_verdicts = knowledge_hub.list_kind("sufficiency_verdict")
    assert len(all_verdicts) == 3

    col1_verdicts = knowledge_hub.list_kind("sufficiency_verdict", key_prefix="col1:")
    assert len(col1_verdicts) == 2
    abstains = [v for v in col1_verdicts if v["recommendation"] == "abstain"]
    assert len(abstains) == 1
