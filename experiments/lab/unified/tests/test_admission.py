from contextlib import redirect_stdout
import io
import json
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

from unified.backends.sglang.client import command
from unified.backends.sglang.owner import Owner
from unified.core.state import RequestState
from unified.protocols.trial import workload
from unified.run import main, matrix


class Admission(unittest.TestCase):
    def setUp(self):
        runner = self.runner = object.__new__(Owner)
        runner.group = {"admission": "ready"}
        runner.chain = True
        runner.lookup = {"open": ("u", 0), "a": ("a", 1), "b": ("b", 1),
                         "old": ("a", 2), "miss": ("m", 1)}
        runner.state = Obj(ready={"a", "b"}, plan=Obj(read_order=("m", "b", "a")),
                           rows={k: RequestState(k, 4, 0, 1, turn=1) for k in "abm"})
        self.queue = [Obj(rid=k) for k in ("open", "health", "miss", "a", "old", "b")]

    def test_ready_first_keeps_unmanaged_position_and_relative_order(self):
        order = self.runner.order(self.queue)
        self.assertEqual([r.rid for r in order], ["a", "health", "b", "open", "miss", "old"])
        self.assertEqual(self.runner.moves["a"], dict(overtaken_initial=1, ready_shift=0))
        self.assertEqual([r.rid for r in self.queue], ["open", "health", "miss", "a", "old", "b"])

    def test_plan_cannot_wait_for_missing_head_or_admit_stale_turn(self):
        self.runner.group["admission"] = "plan"
        order = self.runner.order(self.queue)
        self.assertEqual([r.rid for r in order], ["b", "health", "a", "open", "miss", "old"])
        self.assertEqual(self.runner.moves["b"], dict(overtaken_initial=1, ready_shift=1))
        self.assertEqual(self.runner.moves["a"]["ready_shift"], -1)
        self.runner.state.ready.clear()
        self.assertIs(self.runner.order(self.queue), self.queue)
        self.assertFalse(self.runner.moves)

    def test_fcfs_and_single_wave_use_native_candidates(self):
        self.runner.group["admission"] = "fcfs"
        self.assertIs(self.runner.order(self.queue), self.queue)
        self.runner.chain = None
        self.runner.group = {}
        self.assertIs(self.runner.order(self.queue), self.queue)

    def test_all_policies_share_ready_first_by_default(self):
        cli = ["unified.run", "--chain", "--backend", "sglang", "--output", "unused", "--dry-run"]
        for extra, expected in (([], "ready"), (["--admission", "fcfs"], "fcfs")):
            with patch("sys.argv", cli + extra), redirect_stdout(io.StringIO()) as out:
                main()
            specs = json.loads(out.getvalue())
            self.assertEqual(len(specs), 180)
            self.assertEqual({(s["max_running"], s["admission"]) for s in specs}, {(16, expected)})

    def test_cap_changes_only_native_running_limit(self):
        spec = dict(pack="cal", tier="tight", size=2)
        base = workload(spec)
        expected = command(base, "model", 1)
        index = expected.index("--max-running-requests") + 1
        self.assertEqual(expected[index], "16")
        for limit in (16, 24, 32, 48):
            run = workload(dict(spec, max_running=limit, admission="ready"))
            self.assertEqual(run, dict(base, max_running=limit, admission="ready"))
            args = command(run, "model", 1)
            self.assertEqual(args[index], str(limit))
            self.assertEqual(args[:index] + args[index+1:], expected[:index] + expected[index+1:])

    def test_calibration_sweep_is_one_wave_per_requested_policy(self):
        names = ["MDD", "CacheWise", "Ours", "TripleKV", "Native"]
        runs = list(matrix("sglang", [256], ["cal"], names, 1, 0, tiers=["tight"]))
        self.assertEqual([spec["policy"] for spec in runs], names)

    def test_wave_running_limit_is_independent_of_client_concurrency(self):
        spec = dict(pack="test1", size=64)
        old = workload(spec)
        fixed = workload(dict(spec, max_running=16))
        self.assertEqual(fixed, dict(old, max_running=16))
        for group, expected in ((old, "64"), (fixed, "16")):
            args = command(group, "model", 1)
            self.assertEqual(args[args.index("--max-running-requests") + 1], expected)
            self.assertEqual(len(group["sessions"]), 64)
