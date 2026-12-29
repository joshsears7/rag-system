import threading
from pathlib import Path

from core import brain


def test_brain_collection_is_per_thread():
    seen = {}

    def visitor(name):
        brain.set_collection(name)
        seen[name] = brain._brain_name()

    threads = [threading.Thread(target=visitor, args=(f"v1-{i:08x}-brain",)) for i in range(4)]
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
