import threading
from pathlib import Path

from core import brain


def test_brain_collection_is_per_thread():
    seen = {}

    def visitor(name):
        brain.set_collection(name)
        seen[name] = brain._brain_name()

    threads = [threading.Thread(target=visitor, args=(f"v1-{i:032x}-brain",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == {n: n for n in seen} and len(seen) == 4
    assert brain._brain_name() == brain.BRAIN_COLLECTION


def test_demo_has_no_shared_upload_collection_in_public_mode():
    src = (Path(__file__).parent.parent / "demo.py").read_text()
    assert 'collection_name="user_upload"' not in src
    assert 'collection="user_upload"' not in src
    assert 'UPLOAD_COLLECTION = f"{_VID}-upload" if PUBLIC_DEMO' in src


def test_locked_agent_ignores_model_chosen_collection_and_sql():
    from core import agent

    seen = []

    def fake_retrieve(req):
        seen.append(req.collection)
        raise RuntimeError("stop")

    agent._execute_tool(
        "search_docs",
        {"query": "x", "collection": "v1-someone-else-upload"},
        collection="mine",
        retrieve_fn=fake_retrieve,
        lock_collection=True,
    )
    assert seen == ["mine"]
    out = agent._execute_tool(
        "query_sql", {"question": "x", "database": "/etc/passwd"}, "mine", lock_collection=True
    )
    assert "disabled" in out
    assert all("database" not in t["input_schema"]["properties"] for t in agent.TOOLS)


def test_calculate_is_arithmetic_only():
    from core.agent import _tool_calculate

    assert _tool_calculate("2 + 3 * 4") == "Result: 14"
    assert _tool_calculate("sqrt(16) + pi - pi") == "Result: 4.0"
    for attack in (
        "().__class__.__base__.__subclasses__()",
        "__import__('os').system('id')",
        "(lambda: 1)()",
        "[x for x in (1,)]",
        "9**9**9",
        "'a' * 10",
    ):
        assert _tool_calculate(attack).startswith("Calculation error"), attack


def test_calculate_rejects_expensive_expressions():
    from core.agent import _tool_calculate

    for attack in (
        "factorial(999999999)",
        "perm(10**9, 10**8)",
        "(10**999)*(10**999)*(10**999)*(10**999)*(10**999)",
    ):
        assert _tool_calculate(attack).startswith("Calculation error"), attack


def test_calculate_round_is_bounded():
    from core.agent import _tool_calculate

    assert _tool_calculate("round(3.14159, 2)") == "Result: 3.14"
    assert _tool_calculate("round(1, -999999999)").startswith("Calculation error")
