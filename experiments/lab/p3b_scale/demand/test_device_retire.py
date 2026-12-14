import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

from p3b_scale.demand import device_order
from p3b_scale.demand.check_fit import audit_device


class DeviceTest(unittest.TestCase):
    def setUp(self):
        self.state = NS(_lifetime=NS(retired={"done"}), emit=Mock())
        self.cache = NS(_p3b_demand=self.state, enable_session_radix_cache=False)
        self.component = NS(cache=self.cache, session_ref_eviction_strategy=lambda n: n.priority,
                            tree_core=NS(_is_device_walk_candidate=lambda n: n.available))
        self.done = NS(key=NS(cache_salt="done"), priority=9, id=8, available=True)
        self.live = NS(key=NS(cache_salt="wait"), priority=1, id=9, available=True)

    def test_warmup_and_within_class_keep_native_order(self):
        del self.cache._p3b_demand
        self.assertEqual(device_order.priority(self.component, self.live), 1)
        self.cache._p3b_demand = self.state
        def key(n):
            return device_order.priority(self.component, n)
        self.assertLess(key(self.done), key(self.live))
        self.state._lifetime.retired.clear()
        self.assertLess(key(self.live), key(self.done))

    def test_session_ref_precedes_retirement(self):
        self.cache.enable_session_radix_cache = True
        self.live.priority, self.done.priority = (False, 0, 1), (True, 2, 9)
        self.assertLess(device_order.priority(self.component, self.live), device_order.priority(self.component, self.done))
        self.live.priority = (True, 2, 1)
        self.assertLess(device_order.priority(self.component, self.done), device_order.priority(self.component, self.live))

    def test_only_still_eligible_nodes_count_as_alternatives(self):
        self.component._evict_device_heap = [(device_order.priority(self.component, self.done), self.done)]
        for allowed in (False, True):
            self.done.available = allowed
            device_order.picked(self.component, self.live)
            self.assertIs(self.state.emit.call_args.kwargs["bypassed"], allowed)

    def test_audit_distinguishes_actual_release_and_rejects_bypass(self):
        def event(name, **fields):
            return dict(event="p3b_" + name, pid=7, **fields)
        events = [event("dispatch_ready"), event("retire", sid="done"),
                  event("device_pick", sid="done", retired=True, node=1, bypassed=False),
                  event("device_release", node=1, tokens=128),
                  event("device_pick", sid="wait", retired=False, node=2, bypassed=False),
                  event("device_release", node=2, tokens=64)]
        result = audit_device(events)
        self.assertEqual((result["device_retired_pages"], result["device_live_pages"]), (2, 1))
        for invalid in (events[:-1], events[:1] + events[2:], events[:-1] + [dict(events[-1], node=3)],
                        events[:-2] + [dict(events[-2], bypassed=True), events[-1]]):
            with self.assertRaises(ValueError):
                audit_device(invalid)
