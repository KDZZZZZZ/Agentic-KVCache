"""Fail closed when dispatch evidence mixes versions or control settings."""

from copy import deepcopy
from pathlib import Path
import unittest

import physical


class AuditTests(unittest.TestCase):
    base: physical.Baseline
    derived: dict[str, dict[str, str]]

    @classmethod
    def setUpClass(cls):
        cls.base = physical.Baseline()
        cls.derived = {
            mode: physical.derived_files(cls.base, mode)
            for mode in ("plan", "mdd", "base")
        }

    def example(self):
        b = self.base
        mode = "plan"
        key = b.rows["b", 128, "Ours"]["input"]
        derived = self.derived[mode]
        spec = dict(physical.protocol(b, mode, derived), size=128)
        sources = dict(b.gpu["sources"])
        root = "experiments/lab/unified/"
        old = root + "executor/reclamation.py"
        sources[root + "executor/v1_rules.py"] = sources[old]
        sources[old] = physical.sha(physical.LAB / "p3_v1/binding.py")
        for rel, scalar in derived.items():
            if rel.startswith("executor/"):
                sources[root + rel] = scalar
        data = dict(fingerprint=dict(input=key, spec=spec, sources=sources))
        doc = dict(
            release=b.lock["release"]["sha256"],
            files=derived,
            metrics=dict(input=key),
            counts=dict(n=128, actual=mode, stage="b"),
        )
        return deepcopy((doc, data))

    def test_frozen_input_and_control_set(self):
        doc, data = self.example()
        self.assertEqual(
            physical.verify_identity(self.base, doc, data, self.derived), (128, "plan")
        )
        self.assertEqual(
            len({f["executor/scheduler.py"] for f in self.derived.values()}), 3
        )
        self.assertEqual(
            {f["executor/dispatch_rules.py"] for f in self.derived.values()},
            {physical.sha(Path(physical.__file__).with_name("dispatch_rules.py"))},
        )

    def test_wrong_input_artifact_or_controls(self):
        for field in ("release", "input", "rust", "rules", "slots", "source", "role"):
            with self.subTest(field=field):
                doc, data = self.example()
                fp = data["fingerprint"]
                spec = fp["spec"]
                if field == "release":
                    doc["release"] = "other"
                elif field == "input":
                    fp["input"] = doc["metrics"]["input"] = "self-consistent but wrong"
                elif field == "rust":
                    spec["rust"]["binary"] = "other"
                elif field == "rules":
                    for d in (spec["derived"], doc["files"]):
                        d["executor/dispatch_rules.py"] = "other"
                elif field == "slots":
                    spec["max_running"] = 32
                elif field == "source":
                    fp["sources"].pop(next(iter(fp["sources"])))
                else:
                    doc["counts"]["actual"] = "mdd"
                with self.assertRaises(ValueError):
                    physical.verify_identity(self.base, doc, data, self.derived)
