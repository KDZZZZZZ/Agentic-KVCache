"""Exercise the single-wave protocol without an SGLang installation or a GPU."""
import asyncio
from collections import namedtuple
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from p3b_scale import scale


SESSIONS: list[dict] = [
    dict(session_id=sid, records=[dict(n_pages=pages, gap_us=gap)])
    for sid, pages, gap in [("late", 1, 70000000), ("early", 4096, 103), ("mid", 512, 9000)]
]


class WaveTests(unittest.IsolatedAsyncioTestCase):
    def test_distinct_sessions_and_compact_prefixes(self):
        for source in (SESSIONS[:2], [*SESSIONS[:2], SESSIONS[0]]):
            with self.assertRaisesRegex(ValueError, "distinct"):
                scale.build(source, 3)
        group = scale.build(SESSIONS, 3)
        self.assertEqual(group, scale.build(SESSIONS, 3))
        for session, original, pages in zip(group, SESSIONS, (4, 16, 8), strict=True):
            warm, follow = session["turns"]
            self.assertEqual(session["sid"], original["session_id"])
            self.assertEqual(follow["gap_us"], original["records"][0]["gap_us"])
            end = scale.PAGE * pages
            self.assertEqual(len(warm["ids"]) // scale.PAGE, pages)
            self.assertEqual(warm["ids"][:end], follow["ids"][:end])
            self.assertNotEqual(warm["ids"][end], follow["ids"][end])

    async def run_wave(self, fail=None):
        group = scale.build(SESSIONS, 3)
        log = []
        now = 1000000
        sleepers: dict[int, asyncio.Future] = {}
        ready = asyncio.Event()
        yield_to_loop = asyncio.sleep

        async def sleep(seconds):
            if seconds == .5:  # Post-warm settling time.
                return
            wake = now + round(seconds * 1e6)
            sleepers[wake] = asyncio.get_running_loop().create_future()
            if len(sleepers) == len(group):
                ready.set()
            await sleepers[wake]

        def emit(event, **fields):
            log.append((event, fields))

        async def generate(sid, ids, length):
            emit("warm" if length == 1 else "restore", sid=sid, at=now)
            if length > 1 and sid == fail:
                raise RuntimeError("stream failed")
            return now, now + 5, now + 10, [1] * length, dict(experiment_rid=sid)

        engine = SimpleNamespace(generate=generate, coverage=AsyncMock(return_value=([], [])))
        ctl = SimpleNamespace(stop=False, changed=asyncio.Event(), errors=0, missed_snapshots=0,
                              wait=Mock(), arrive=Mock())

        async def run():
            await ctl.changed.wait()
            emit("cleanup", stopped=ctl.stop)

        def start():
            emit("start", count=ctl.wait.call_count)
            return run()

        ctl.run = start
        replay = SimpleNamespace(Controller=lambda *args: ctl, clock=lambda: now,
                                 Wait=namedtuple("Wait", "sid ids due use"), bucket=lambda pages: 0,
                                 lcp=lambda a, b: next(i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]))
        with patch.dict("sys.modules", gpu_replay=replay), patch.object(scale.asyncio, "sleep", sleep):
            trial = asyncio.create_task(scale.barrier_trial(engine, group, "Ours", 1, [7], 16, emit))
            await asyncio.wait_for(ready.wait(), timeout=2)
            for wake in sorted(sleepers):
                now = wake
                sleepers[wake].set_result(None)
                await yield_to_loop(0)
            ok = await asyncio.wait_for(trial, timeout=2)
        self.assertEqual(ok, fail is None)
        self.assertEqual([event for event, _ in log[:8]],
                         ["warm"] * 3 + ["warm_state"] + ["tool_wait"] * 3 + ["start"])
        self.assertEqual(log[7][1]["count"], 3)
        for call, session in zip(ctl.wait.call_args_list, group, strict=True):
            w = call.args[0]
            warm, follow = session["turns"]
            self.assertEqual((w.sid, w.ids, w.due, w.use),
                             (session["sid"], warm["ids"][:-8], 1000000 + follow["gap_us"], 7))
        self.assertEqual([call.args[0] for call in ctl.arrive.call_args_list], ["early", "mid", "late"])
        self.assertEqual([(d["sid"], d["at"]) for e, d in log if e == "restore"],
                         [("early", 1000103), ("mid", 1009000), ("late", 71000000)])
        self.assertEqual(log[-2], ("cleanup", {"stopped": True}))
        self.assertEqual(log[-1], ("trial_end", dict(request_failures=int(fail is not None),
                                                    control_errors=0, missed_snapshot_ticks=0)))
        return log

    async def test_barrier_and_staggered_returns(self):
        log = await self.run_wave()
        self.assertEqual([d["actual_lcp_pages"] for e, d in log if e == "request"], [16, 8, 4])
        self.assertTrue(all(d["sent_us"] == d["due_us"] for e, d in log if e == "request"))

    async def test_failed_restore_is_recorded_and_other_sessions_finish(self):
        log = await self.run_wave("mid")
        self.assertEqual([d for e, d in log if e == "request_failure"],
                         [dict(sid="mid", error="stream failed")])
        self.assertEqual([d["sid"] for e, d in log if e == "session_end"], ["early", "late"])
