"""Regression tests for a bounded second candidate after a real capacity rejection."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from p3b_scale.demand.check_fit import audit_fit
from p3b_scale.demand.fit_owner import Probe, status


def request(rid, tokens):
    return NS(rid=rid, cache_request_handle=rid, origin_input_ids=range(tokens),
              sampling_params=NS(max_new_tokens=32), output_ids=[])


class FitTest(unittest.TestCase):
    def setUp(self):
        self.queue = [request("head", 800), request("smaller", 400), request("tiny", 200)]
        self.reads = NS(demands={}, demand_ready=Mock(return_value=None))
        self.cache = NS(linker=None, _native_storage_reads=lambda: self.reads, ongoing_prefetch={},
                        _is_pp_ticketed=lambda handle: False, storage_prefetch_retries=None)
        self.log: list[dict] = []
        self.probe = Probe(lambda event, **kw: self.log.append(dict(event=event, **kw)))

    def test_demand_tail_and_unfinished_read_are_never_promoted(self):
        head = self.queue[0]
        self.reads.demands["head"] = NS(resume_tokens=(7,))
        self.reads.demand_ready.return_value = True
        self.assertIsNone(status(self.cache, head))
        self.reads.demands["head"].resume_tokens = None
        self.assertIs(status(self.cache, head), True)
        self.reads.demand_ready.return_value = False
        self.assertIs(status(self.cache, head), False)
        self.reads.demand_ready.return_value = None
        self.cache.ongoing_prefetch["head"] = object()
        self.assertIsNone(status(self.cache, head))

    def test_rejected_head_cannot_block_smaller_ready_job(self):
        original = list(self.queue)
        self.probe.observe(self.cache, self.queue, False)
        # The observed hint may become stale before the admission attempt.
        self.cache.ongoing_prefetch["tiny"] = object()
        local = list(self.queue)
        self.assertTrue(self.probe.offer(self.cache, local, 0))
        self.assertEqual(local, [original[0], original[1]])
        self.assertEqual(self.queue, original)
        self.assertFalse(self.probe.offer(self.cache, local, 1))
        self.probe.finish([original[1]])
        self.assertTrue(self.log[-1]["accepted"])
        self.probe.observe(self.cache, self.queue, False)
        self.assertFalse(self.probe.offer(self.cache, list(self.queue), 0))

    def test_equal_cost_no_offer_and_retraction_recorded(self):
        self.probe.observe(self.cache, self.queue, True)
        self.cache.ongoing_prefetch["tiny"] = object()
        self.probe.observe(self.cache, self.queue, True)
        self.assertEqual(self.log[-1]["changes"], [["tiny", None]])
        self.assertFalse(self.probe.offer(self.cache, self.queue, 1))
        self.assertFalse(self.probe.offer(self.cache, self.queue[::-1], 0))

    def test_repeat_rejection_bounded_even_if_alternative_did_not_fit(self):
        self.probe.observe(self.cache, self.queue, False)
        trial = list(self.queue)
        self.assertTrue(self.probe.offer(self.cache, trial, 0))
        self.assertEqual([r.rid for r in trial], ["head", "tiny"])
        self.probe.finish([])
        self.assertFalse(self.log[-1]["accepted"])
        self.assertFalse(self.probe.offer(self.cache, list(self.queue), 0))

    def test_audit_requires_real_admission_and_original_gate(self):
        def event(kind, **kw):
            return dict(event="p3b_" + kind, at_ns=1000, pid=1, **kw)

        events = [event("dispatch_ready"), event("enqueue", rid="a"), event("enqueue", rid="b"),
                  event("fit_scan", queued=2, full=False, ready=2, changes=[["a", True], ["b", True]]),
                  event("gate", rid="a", ready=True),
                  event("fit_reject", rid="a", running=1, selected=0, can_try=True),
                  event("fit_offer", blocker="a", candidate="b", candidate_tokens=10, blocked_tokens=20),
                  event("gate", rid="b", ready=True), event("fit_result", candidate="b", accepted=True),
                  event("admit", rid="b"), event("admit", rid="a")]
        self.assertEqual(audit_fit(events, 1, {"a", "b"})["fit_admitted"], 1)
        for index in (5, 7, 8, 9):
            with self.subTest(index=index), self.assertRaises(ValueError):
                audit_fit(events[:index] + events[index + 1:], 1, {"a", "b"})
