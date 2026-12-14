"""No SGLang server, GPU or persistent candidate results in these tests."""
import csv
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .baseline import HERE, Baseline
from .runner import execute_candidate
from .runtime import sha, unpack


class Runner(unittest.TestCase):
    def cli(self, *args):
        return subprocess.check_output([sys.executable, "-B", "-m", "p3_v1", *args],
                                       cwd=HERE.parent, text=True).splitlines()

    def test_control_is_always_read_only(self):
        for action in ("plan", "run", "compare"):
            lines = self.cli(action, "MDD-Base", "--sizes", "64")
            self.assertEqual(len(lines), 2)
            self.assertTrue(all("MDD frozen" in line for line in lines))

    def test_archived_executors_and_binding(self):
        for name in ("Lazy-Prefix", "Return-2"):
            lines = self.cli("plan", name)
            self.assertEqual(len(lines), 6)
            self.assertTrue(all(f"{name} " in line and "reclaim=lru predecessors=True" in line
                                for line in lines))
        path = HERE.parent / "planners/Lazy-Prefix.py"
        lines = self.cli("plan", "snapshot:" + str(path), "--sizes", "64")
        self.assertTrue(all("reclaim=plan predecessors=False" in line for line in lines))

    def test_reuse_only_exact_hits_and_never_execute_a_control(self):
        base = Baseline()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp).resolve()
            plugin = root / "Example.py"
            dep = root / "dep.py"
            plugin.write_text("DEPENDENCIES = ('dep.py',)\ndef decide(*args): pass\n")
            dep.write_text("value = 1\n")
            args = SimpleNamespace(policy=f"p1:{plugin}", sizes=[64], command="run",
                                   storage=tmp, runtime=None, model=None)
            cache = root / "cache"
            measured = []

            def fake(stage, dest, spec, group, settings):
                self.assertEqual(spec["policy"], args.policy)
                size = spec["size"]
                measured.append((stage, size))
                f = dest / "events.jsonl.gz"
                f.write_bytes(b"test receipt")
                controls = base.rows[stage, size, "Ours"]
                return {k: controls[k] for k in ("n", "ready_us", "admission_us")}, {f.name: sha(f)}

            def call():
                execute_candidate(base, args, "a", cache)

            # The separate CLI test exercises the real isolated imports.
            lab = unpack(base, "a", root)
            with patch.object(sys, "path", [str(lab), *sys.path]), \
                    patch("p3_v1.runner.activate"), patch("p3_v1.runner.check_machine") as check, \
                    patch("p3_v1.runner.measure", fake):
                call()
                call()
                self.assertEqual(check.call_count, 1)
                args.sizes = [64, 128]
                call()
                self.assertEqual(measured, [("a", 64), ("a", 128)])
                with next(cache.rglob("comparison-64-128.csv")).open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), 10)
                args.command = "compare"
                call()
                old = next(cache.glob("*/64/events.jsonl.gz"))
                old.write_bytes(b"changed")
                args.command = "run"
                with self.assertRaisesRegex(ValueError, "evidence changed"):
                    call()
                self.assertEqual(len(measured), 2)
                dep.write_text("value = 2\n")
                args.sizes = [64]
                call()
                self.assertEqual(measured[-1], ("a", 64))
                self.assertEqual(len(measured), 3)
                self.assertEqual(len(list(cache.glob("*/64/result.json"))), 2)
