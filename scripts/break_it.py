"""Puts one bug at a time into a copy of the interpreter and checks that the property test notices.

A security test that stays green when the security is removed is worth nothing.

    python scripts/break_it.py
"""

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUGS = {
    "forget the branch that did not run": ("if self.strict and why != USER:\n            for name", "if False:\n            for name"),
    "forget break and continue": ("if not any(isinstance(n, (ast.Break, ast.Continue)) for n in ast.walk(node)):", "if True:"),
    "forget which item was changed": ("return Value(data, box.label).taint(why)  # which", "return Value(data, box.label)  # which"),
    "forget what a list was sorted by": ("why = join_all([box.label, *(k.full_label() for k in keys),", "why = join_all([box.label,"),
    "forget what 'and' skipped": (
        "                if self.strict:\n                    self.control = self.control.join(label)\n                if _truth(value)",
        "                if _truth(value)"),
    "forget what a comprehension filtered on": ("shape = shape.join(test.full_label())", "pass"),
    "forget how long a loop ran": ("            taint(why)\n            for item", "            for item"),
}


def caught(bug: str) -> bool:
    good, bad = BUGS[bug]
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder)
        for part in ("airlock", "tests"):
            shutil.copytree(ROOT / part, copy / part)
        file = copy / "airlock" / "interpreter.py"
        source = file.read_text()
        if good not in source:
            raise SystemExit(f"cannot place this bug any more: {bug}")
        file.write_text(source.replace(good, bad, 1))
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", folder, "-k", "steer",
             "-o", f"pythonpath={copy} {copy / 'tests'}", str(copy / "tests" / "test_noninterference.py")],
            capture_output=True, text=True, cwd=folder, env={**os.environ, "PYTHONPATH": folder})
        return run.returncode == 1 and "AssertionError" in run.stdout


def main() -> None:
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        found = list(pool.map(caught, BUGS))
    for bug, ok in zip(BUGS, found, strict=True):
        print("caught" if ok else "MISSED", "-", bug)
    sys.exit(not all(found))


if __name__ == "__main__":
    main()
