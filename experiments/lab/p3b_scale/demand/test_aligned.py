"""A real installed owner, controlled pending prefixes and a single issuing slot."""
from queue import Queue
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from p3b_scale.demand import aligned, check_global, global_owner, install, joint, resident
from p3b_scale.demand.test_joint import engine, load_hook


class SelectionTest(unittest.TestCase):
    def test_first_hint_even_if_it_will_miss_the_deadline(self):
        plan = NS(order=[1, 0], delay=[0, 0])
        waiting = {i: NS(sid=i, due=now, retry_at=0, attempted=None) for i, now in enumerate([100, 2])}
        seen = [(w, 0, 0) for w in waiting.values()]
        ctl = NS(pending=waiting, batch=16, e=NS(page=64), name="MDD-Base", delta=2)
        args = (ctl, plan, seen, [(2, 0, 100, 5), (4, 0, 2, 5)], 0, 1)
        self.assertEqual(aligned.first_hint(*args), ([(1, 256, 4)], [], True))
        plan.order.reverse()
        self.assertEqual(aligned.first_hint(*args), ([(1, 256, 4)], [], True))
        ctl.name = "Ours"
        self.assertEqual(aligned.first_hint(*args), ([(0, 128, 2)], [], False))

    def test_deadline_cannot_change(self):
        state = NS()
        global_owner.remember(state, {"a": (0, 2000, 1), "b": (0, 4000, 0)})
        global_owner.remember(state, {"b": (64, 4000, 0)})
        self.assertEqual(state.opening, ["a", "b"])
        with self.assertRaises(ValueError):
            global_owner.remember(state, {"b": (64, 9000, 0)})


@unittest.skipUnless(joint.BASE.is_dir(), "requires the pinned WSL runtime")
class InstalledTest(unittest.TestCase):
    def test_owner_projects_full_snapshot(self):
        base, native = aligned.build()
        self.addCleanup(native.close)
        modules = {s: ModuleType(s) for s in ("sglang", "sglang.srt", "sglang.srt.mem_cache")}
        cache = modules["sglang.srt.mem_cache"]
        for rel in (aligned.OWNER, aligned.PLAN, aligned.LIFETIME, install.HOOK):
            module = load_hook(base / rel)
            setattr(cache, rel.stem, module)
            modules["sglang.srt.mem_cache." + rel.stem] = module
        with patch.dict(sys.modules, modules):
            for policy in ("Ours", "MDD-Base"):
                self.check_owner(policy, cache, native)

    def check_owner(self, policy, modules, native):
        e = engine(policy)
        e.free = 128
        e.executor._p3b_prefixes = (None, e.registered)
        batch = NS(_pending=lambda _: set(), _coverage=lambda *a: dict(gpu=[], host=[]))
        dispatch = modules.p3b_demand.Dispatch(policy, 1, 10, native, e.emit, e.executor, batch)
        dispatch.in_service = set()
        e.cache._p3b_demand = dispatch
        e.cache.cache_controller.prefetch_buffer = Queue()
        mapping = {"engine-cold": (0, 101, 0), "engine-hot": (0, 80, 1), "engine-other": (0, 110, 2)}
        modules.p3b_joint.commit_targets(e.cache, mapping, 99)
        ops = [NS(id=i, handle=i, token_ids=NS(cache_salt="engine-" + sid), storage_start=0,
                  storage_hit_count=(4 if i == 0 else 1) * 64, request_id=sid,
                  native_demands=[] if i else [NS(rid=sid)], is_terminated=lambda: False)
               for i, sid in enumerate(["hot", "cold"])]
        e.cache.ongoing_prefetch = {op.handle: NS(operation=op) for op in ops}
        with patch.object(modules.p3b_global_owner, "monotonic_ns", return_value=100_000):
            dispatch.order(e.cache, ops, lambda op: not op.native_demands)
        log = e.events[-1]
        self.assertEqual(log["global_plan"]["sids"], list(dispatch.registered))
        self.assertEqual(log["global_plan"]["demand"], [True, False])
        self.assertEqual(log["ordered_sids"], [op.token_ids.cache_salt for op in ops])
        self.assertEqual(log["order"], [1, 0] if policy == "Ours" else [0, 1])
        log["global_plan"]["initial"] = list(mapping)
        result = check_global.replay(log, policy, 1, resident.methods.decide)
        self.assertEqual(result["future_candidates"], 2)
        dispatch.issue(e.cache, ops[0])
        self.assertEqual(bool(dispatch.in_service), policy == "MDD-Base")
