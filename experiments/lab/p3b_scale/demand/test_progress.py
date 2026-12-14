"""Single-owner staging and single-scheduler control correlation."""
import asyncio
from queue import Queue
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from p3b_scale.demand import check_progress, poll_owner


class ProgressAuditTest(unittest.TestCase):
    def test_only_count_work_inside_the_recorded_poll(self):
        events = [dict(event="p3b_progress_ready", stride=4),
                  dict(event="p3b_query_seen", op_id=1, at_ns=100),
                  dict(event="p3b_issue", op_id=1, at_ns=108),
                  dict(event="p3b_owner_poll", start_ns=99, at_ns=129),
                  dict(event="p3b_publish", op_id=1, at_ns=150)]
        result = check_progress.audit_progress(events)
        self.assertEqual((result["owner_poll_issues"], result["owner_poll_publications"]), (1, 0))
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            check_progress.audit_progress(events[:1] + events[2:])

    def test_require_physical_credit_to_match_victims(self):
        events: list[dict] = [dict(event="p3b_progress_ready", stride=4), dict(event="p3b_retire", sid="s"),
                  dict(event="p3b_host_evict", retired_freed_pages=1, retired_bypass_pages=0,
                       retired_available_pages=1, freed_pages=1,
                       victims=[dict(sid="s", start_token=0, end_token=64, retired=True)])]
        self.assertEqual(check_progress.audit_progress(events)["retired_pages_freed"], 1)
        events[-1]["retired_bypass_pages"] = 1
        with self.assertRaisesRegex(ValueError, "Bypassed"):
            check_progress.audit_progress(events)


class ReplyTest(unittest.IsolatedAsyncioTestCase):
    async def test_two_outstanding_commands_can_reply_in_reverse(self):
        sent: list = []
        channel = poll_owner.ControlReplies(sent.append, 1)
        a, b = NS(request_id="a"), NS(request_id="b")
        first = asyncio.create_task(channel(a))
        second = asyncio.create_task(channel(b))
        await asyncio.sleep(0)
        self.assertEqual(sent, [a, b])
        with self.assertRaises(ValueError):
            await channel(a)
        channel.handle_recv(b)
        self.assertEqual(await second, [b])
        self.assertFalse(first.done())
        channel.handle_recv(a)
        self.assertEqual(await first, [a])
        self.assertFalse(channel.pending)
        with self.assertRaises(ValueError):
            channel.set_fan_out(2)

    async def test_cancellation_does_not_misdeliver_a_late_reply(self):
        channel = poll_owner.ControlReplies(lambda obj: None, 1)
        old = asyncio.create_task(channel(NS(request_id="old")))
        await asyncio.sleep(0)
        old.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await old
        new = asyncio.create_task(channel(NS(request_id="new")))
        await asyncio.sleep(0)
        channel.handle_recv(NS(request_id="old"))
        self.assertFalse(new.done())
        channel.handle_recv(NS(request_id="new"))
        self.assertEqual((await new)[0].request_id, "new")


class PollTest(unittest.TestCase):
    def test_owner_only_and_no_extra_drain_for_a_busy_lane(self):
        cc = NS(prefetch_hit_queue=Queue(), ack_prefetch_queue=Queue(), prefetch_buffer=Queue())
        state = NS(emit=Mock())
        cache = NS(cache_controller=cc, ongoing_prefetch={}, drain_storage_control_queues=Mock())
        poll = poll_owner.OwnerPoll(cache)
        cc.prefetch_hit_queue.put(1)
        poll(None, None, None)
        cache.drain_storage_control_queues.assert_not_called()
        cache._p3b_demand = state
        poll(None, None, None)
        cc.prefetch_hit_queue.get()
        cc.prefetch_buffer.put(1)
        cache.ongoing_prefetch[1] = NS(operation=NS(host_allocation_deferred="io"))
        poll(None, None, None)
        self.assertEqual(cache.drain_storage_control_queues.call_count, 1)
        cc.ack_prefetch_queue.put(1)
        poll(None, None, None)
        cc.ack_prefetch_queue.get()
        cc.prefetch_buffer.get()
        poll(None, None, None)
        self.assertEqual(cache.drain_storage_control_queues.call_count, 3)
        poll.owner = -1
        with self.assertRaises(RuntimeError):
            poll(None, None, None)
