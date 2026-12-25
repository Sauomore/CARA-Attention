# -*- coding: utf-8 -*-
"""Dependency-free test runner for CARA-Attention.

Usage:
    python tests/run_tests.py                 # all tests in tests/test_*.py
    python tests/run_tests.py test_codes      # selected module(s)

Every test is also discoverable by pytest: ``pytest -q tests``.
"""
from __future__ import annotations

import importlib.util
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
for _p in (str(ROOT), str(TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    names = [Path(a).stem for a in argv] if argv else sorted(p.stem for p in TESTS.glob("test_*.py"))
    if not names:
        print("no test files found")
        return 1
    total = passed = 0
    failed: list[str] = []
    t0 = time.time()
    for name in names:
        path = TESTS / f"{name}.py"
        if not path.exists():
            print(f"[{name}] MISSING {path}")
            failed.append(name)
            continue
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        fns = [(k, v) for k, v in vars(mod).items() if k.startswith("test_") and callable(v)]
        print(f"\n[{name}] {len(fns)} tests")
        for k, fn in fns:
            total += 1
            t1 = time.time()
            try:
                fn()
            except Exception:  # noqa: BLE001
                failed.append(f"{name}::{k}")
                print(f"  FAIL {k} ({time.time() - t1:.2f}s)")
                traceback.print_exc()
            else:
                passed += 1
                print(f"  PASS {k} ({time.time() - t1:.2f}s)")
    print(f"\n{'=' * 64}\n{passed}/{total} tests passed in {time.time() - t0:.1f}s")
    if failed:
        print("FAILED:")
        for f in failed:
            print("  -", f)
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
