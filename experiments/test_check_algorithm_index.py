"""Ensure one planner name always identifies one implementation."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_algorithm_index as index  # noqa: E402


class PluginNames(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        lab = Path(tmp.name) / "lab"
        self.planners = lab / "planners"
        self.planners.mkdir(parents=True)
        self.cert = Path(tmp.name) / "certified"
        self.cert.mkdir()
        locations = patch.multiple(index, LAB=lab, CERT=self.cert)
        locations.start()
        self.addCleanup(locations.stop)

    def register(self, directory, name):
        path = directory / f"{name}.py"
        path.write_text("def decide(jobs, capacity, delta): pass\n", encoding="utf8")
        return path

    def test_builtin_name_is_reserved(self):
        self.register(self.planners, "Ours")
        with self.assertRaisesRegex(ValueError, "Ours"):
            index.plugins()

    def test_duplicate_across_directories(self):
        for directory in (self.planners, self.cert):
            self.register(directory, "Example")
        with self.assertRaisesRegex(ValueError, "Example"):
            index.plugins()

    def test_helpers_are_not_planners(self):
        self.register(self.planners, "_private")
        (self.cert / "Example.py").write_text("def helper(): pass\n", encoding="utf8")
        example = self.register(self.planners, "Example")
        self.assertEqual(index.plugins(), {"Example": example})


if __name__ == "__main__":
    unittest.main()
