"""Offline checks for file readiness and the single-use initial observation."""
import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

from p3b_scale.warm import PrimedController, ready
from gpu_replay import Wait, clock


def files(count, size):
    return dict(mode="as_written", files=count, logical_bytes=size)


def engine():
    return SimpleNamespace(
        page=64, capacity=8,
        request=AsyncMock(return_value={"experiment_pool": {"page_bytes": 32, "host_free_tokens": 128}}),
        coverage=AsyncMock(return_value=([], [(0, 64)])),
    )


GROUP = [dict(sid="a", turns=[dict(ids=[1] * 135)]), dict(sid="b", turns=[dict(ids=[2] * 67)])]


class WarmTests(unittest.IsolatedAsyncioTestCase):
    async def test_wait_for_file_count_and_bytes_before_observing(self):
        e = engine()
        prep = Mock(side_effect=[files(2, 64), files(3, 95), files(3, 96)])
        emit = Mock()

        async def pause(seconds):
            self.assertEqual(seconds, 1)
            e.coverage.assert_not_awaited()

        with patch.object(asyncio, "sleep", pause):
            coverage, free, result = await ready(e, GROUP, prep, emit)
        self.assertEqual(prep.call_count, 3)
        self.assertEqual(result, files(3, 96))
        self.assertEqual(free, 2)
        self.assertEqual(coverage, {s: dict(gpu=[], host=[(0, 64)]) for s in ("a", "b")})
        e.coverage.assert_has_awaits([call("a", [1] * 128), call("b", [2] * 64)], any_order=True)
        self.assertEqual(e.request.await_count, 2)

    async def test_incomplete_write_times_out_without_snapshot(self):
        e, emit = engine(), Mock()
        with self.assertRaises(TimeoutError):
            await ready(e, GROUP, lambda: files(3, 95), emit, timeout=.05)
        e.coverage.assert_not_awaited()
        self.assertEqual(emit.call_args.args, ("warm_timeout",))
        self.assertEqual(emit.call_args.kwargs["expected_bytes"], 96)

    async def test_partial_snapshot_and_subsequent_live_refresh(self):
        e, emit = engine(), Mock()
        coverage: dict[str, dict[str, list]] = {"a": dict(gpu=[], host=[])}
        ctl = PrimedController(e, "A", 100, 2, emit, initial=(coverage, 4))
        for sid in ("a", "b"):
            ctl.wait(Wait(sid, [1] * 64, clock() + 5_000_000, 1))
        await ctl.tick()
        e.coverage.assert_awaited_once_with("b", [1] * 64)
        e.request.assert_not_awaited()
        emit.assert_called_with("snapshot", pending=2, jobs=2, free=4, missing=1)
        await ctl.tick()
        e.request.assert_awaited_once_with("/v1/kv/capabilities")
        self.assertEqual(e.coverage.await_count, 3)
        emit.assert_called_with("snapshot", pending=2, jobs=2, free=2, missing=0)
        self.assertIn("a", coverage)

    async def test_full_wave_has_no_observation_http_on_first_tick(self):
        e, emit = engine(), Mock()
        coverage: dict[str, dict[str, list]] = {str(i): {"gpu": [], "host": []} for i in range(128)}
        ctl = PrimedController(e, "A", 100, 2, emit, initial=(coverage, 8))
        due = clock() + 5_000_000
        for sid in coverage:
            ctl.wait(Wait(sid, [1] * 64, due, 1))
        await ctl.tick()
        e.coverage.assert_not_awaited()
        e.request.assert_not_awaited()
        emit.assert_called_with("snapshot", pending=128, jobs=128, free=8, missing=128)
        self.assertIs(ctl.e, e)

    async def test_snapshot_discarded_on_first_tick_failure(self):
        e = engine()
        ctl = PrimedController(e, "A", 100, 2, Mock(), initial=({}, 4))
        ctl.wait(Wait("a", [1] * 64, clock() + 5_000_000, 1))
        e.coverage.side_effect = RuntimeError("unavailable")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            await ctl.tick()
        self.assertIs(ctl.e, e)
        e.coverage.side_effect = None
        await ctl.tick()
        e.request.assert_awaited_once_with("/v1/kv/capabilities")
