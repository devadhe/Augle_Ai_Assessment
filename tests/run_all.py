"""Minimal runner (works without pytest): python tests/run_all.py"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
failed = 0
for name in ("test_geometry", "test_coco_and_auditor"):
    module = importlib.import_module(name)
    for attr in dir(module):
        if attr.startswith("test_"):
            try:
                getattr(module, attr)()
                print("PASS", name, attr)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print("FAIL", name, attr, repr(exc))
sys.exit(1 if failed else 0)
