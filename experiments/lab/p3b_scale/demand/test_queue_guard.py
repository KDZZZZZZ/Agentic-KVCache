import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest

from p3b_scale.demand import physical, queue_guard, retired_first
from p3b_scale.demand.check_fit import audit_queue
from p3b_scale.demand.test_physical import Tree


class QueueGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / retired_first.PHYSICAL
            path.parent.mkdir(parents=True)
            shutil.copyfile(physical.__file__, path)
            retired_first.apply(root)
            queue_guard.patch_host(path)
            spec = importlib.util.spec_from_file_location("guarded_host", path)
            assert spec and spec.loader
            cls.host = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.host)

    def setUp(self):
        self.tree = Tree()
        self.waiting = self.tree.leaf("waiting", 2)
        self.future = self.tree.leaf("future", 1)

    def choose(self, pages, strict=False, retired=(), targets=None):
        return self.host._plan(self.tree, 0, pages * 64, {}, strict, targets or {}, None,
                               retired, {"waiting"})

    def test_live_demand_uses_unqueued_first_but_can_progress(self):
        self.assertEqual(list(self.choose(1)[0]), [self.future])
        self.assertEqual(list(self.choose(2)[0]), [self.future, self.waiting])

    def test_hint_cannot_claim_a_waiter_or_a_locked_alternative(self):
        plan, missing, *_ = self.choose(2, strict=True)
        self.assertEqual(list(plan), [self.future])
        self.assertEqual(missing, 64)
        self.future.component_data[0].host_lock_ref = 1
        self.assertFalse(self.choose(1, strict=True)[0])

    def test_old_protection_and_retirement_precedence_survive(self):
        self.assertEqual(list(self.choose(1, targets={"future": (64, 9, 4)})[0]), [self.waiting])
        done = self.tree.leaf("done", 1)
        self.assertEqual(list(self.choose(1, retired={"done"})[0]), [done])

    def test_audit_catches_hint_damage_and_false_queue_flags(self):
        events = [dict(event="p3b_enqueue", sid="q", at_ns=1000),
                  dict(event="p3b_host_evict", kind="demand", at_ns=1200, waiting=1, strict=False,
                       victims=[dict(sid="q", queued=True, start_token=0, end_token=128)]),
                  dict(event="p3b_retire", sid="q", at_ns=2000)]
        self.assertEqual(audit_queue(events, 1)["queue_demand_pages"], 2)
        events[1].update(kind="prefetch", strict=True)
        with self.assertRaisesRegex(ValueError, "prefetch"):
            audit_queue(events, 1)
        events[1]["victims"][0]["queued"] = False
        with self.assertRaisesRegex(ValueError, "queue"):
            audit_queue(events, 1)
