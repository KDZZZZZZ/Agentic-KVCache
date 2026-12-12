"""Check that the inexpensive screen is confined to calibration and can be reused."""
from importlib.machinery import PathFinder
import shutil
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

    def test_concurrent_publication_rejects_distinct_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, stage = Path(tmp) / "published", Path(tmp) / "pending"
            spec = {"method": "test"}
            for path, cost in [(folder, 5), (stage, 7)]:
                path.mkdir()
                files = {}
                for name in ("timing.csv", "closed.csv", "fresh.csv", "summary.csv"):
                    (path / name).write_text(str(cost) if name == "closed.csv" else "same")
                    files[name] = q.e.sha(path / name)
                result = {"cost": cost}
                q.matrix.dump(path / "manifest.json", dict(spec=spec, result=result, files=files,
                              checksum=q.e.digest([spec, result, files])))
            with self.assertRaisesRegex(ValueError, "disagree"):
                q.publish(stage, folder, spec)
            self.assertEqual(q.verified(folder, spec), {"cost": 5})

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
            directory = Path(tmp) / "published"
            directory.mkdir()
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
            # A second process finished the same experiment before publication.
            staged = Path(tmp) / "staged"
            staged.mkdir()
            for name in (*files, "manifest.json"):
                shutil.copyfile(directory / name, staged / name)
            self.assertEqual(q.publish(staged, directory, spec), result)
            self.assertTrue(staged.is_dir())
            (directory / "closed.csv").write_text("changed\n")
            with self.assertRaises(ValueError):
                q.verified(directory, spec)
            with self.assertRaises(ValueError):
                q.publish(staged, directory, spec)
