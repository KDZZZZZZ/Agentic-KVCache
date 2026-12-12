"""Check that the inexpensive screen is confined to calibration and can be reused."""
from importlib.machinery import PathFinder
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import quick_eval as q


class QuickScreen(unittest.TestCase):
    def test_spawn_still_resolves_cpu_runner_after_screen_import(self):
        spec = PathFinder.find_spec("run")
        assert spec is not None and spec.origin is not None
        self.assertEqual(Path(spec.origin).resolve(), q.e.methods.CPU / "run.py")

    def test_registry_and_controls(self):
        registry = q.candidates()
        self.assertIn("Ours", registry)
        self.assertIn("Relocate-1", registry)
        self.assertNotIn("TripleKV-Oracle", registry)
        self.assertEqual(len(q.references()), 36)

    def test_main_matches_all_locked_control_scores(self):
        spec = q.spec_for("Ours", None)
        with patch.object(q.e, "run", wraps=q.e.run) as run:
            rows = q.closed("Ours", None, spec)
        self.assertEqual(len(rows), 18)
        self.assertEqual(run.call_count, 18)
        for record in run.call_args_list:
            self.assertEqual(record.args[0][0]["case"]["pack"], "cal")
        self.assertTrue(all(r["J_us"] == r["Ours"] for r in rows))
        overall = [r for r in q.compare(rows) if r["control"] == "Ours" and r["data"] == "ALL"]
        self.assertEqual(overall[0]["ties"], 18)

    def test_incomplete_and_tampered_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            files = {}
            for name in ("timing.csv", "closed.csv", "fresh.csv", "summary.csv"):
                path = directory / name
                path.write_text("header\n")
                files[name] = q.e.sha(path)
            spec = {"method": "example"}
            result = {"hits": 5}
            q.matrix.dump(directory / "manifest.json", dict(spec=spec, result=result, files=files,
                          checksum=q.e.digest([spec, result, files])))
            self.assertEqual(q.verified(directory, spec), result)
            (directory / "closed.csv").write_text("changed\n")
            with self.assertRaises(ValueError):
                q.verified(directory, spec)
