"""Exercise the trace statements and, in WSL, the actual patched transfer loop."""

import ast
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from textwrap import dedent
from types import SimpleNamespace
from typing import Any
import unittest

from p3b_scale.demand import trace_patch as trace

BASE = Path("/var/tmp/agentic-kv-p3b-runtime-762106e-batch-v4")


class TraceTest(unittest.TestCase):
    def setUp(self):
        self.events: list[dict] = []
        self.env: dict[str, Any] = {
            "time": SimpleNamespace(monotonic_ns=lambda: 101),
            "_p3b_trace": lambda event, **fields: self.events.append(dict(event=event, **fields)),
        }

    def test_gate_transitions_reset_on_each_enqueue(self):
        req = SimpleNamespace(rid="a", cache_salt="s", time_stats=SimpleNamespace(
            wait_queue_entry_time=0.25, last_forward_entry_time=1.5))
        self.env.update(req=req, is_retracted=False, admitted=[req])
        exec(dedent(trace.ENQUEUE), self.env)
        for value in (False, False, True, True, False, True):
            self.env["prefetch_done"] = value
            exec(dedent(trace.GATE), self.env)
        exec(dedent(trace.ADMIT), self.env)
        self.env["is_retracted"] = True
        exec(dedent(trace.ENQUEUE), self.env)
        exec(dedent(trace.GATE), self.env)
        self.assertEqual(self.events[0]["entry_ns"], 250_000_000)
        self.assertEqual(self.events[5]["admit_ns"], 1_500_000_000)
        self.assertTrue(self.events[6]["retracted"])
        self.assertTrue(all((e["rid"], e["sid"]) == ("a", "s") for e in self.events))
        self.assertEqual([e["ready"] for e in self.events if e["event"] == "p3b_gate"],
                         [False, True, False, True, True])

    def test_unsalted_operation(self):
        self.env.update(operation=SimpleNamespace(request_id="b", token_ids=[4], id=7),
                        batch_hashes=["x", "y"], i=16, hit_pages=1, _p3b_start_ns=88)
        exec(dedent(trace.READ), self.env)
        self.assertEqual(self.events, [dict(event="p3b_read", rid="b", sid=None,
                                            op_id=7, offset_pages=16, pages=2, completed=1,
                                            start_ns=88, end_ns=101)])

    @contextmanager
    def source_copy(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / trace.MANAGERS).mkdir(parents=True)
            for name in trace.PINNED:
                (path / name).write_bytes((BASE / name).read_bytes())
            yield path

    @unittest.skipUnless(BASE.is_dir(), "requires the pinned WSL runtime")
    def test_validate_before_writing(self):
        with self.source_copy() as path:
            (path / trace.CONTROLLER).write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                trace.patch_runtime(path)
            self.assertEqual((path / trace.SCHEDULER).read_bytes(), (BASE / trace.SCHEDULER).read_bytes())

    @unittest.skipUnless(BASE.is_dir(), "requires the pinned WSL runtime")
    def test_pinned_transfer_batches_and_short_read(self):
        with self.source_copy() as path:
            manifest = trace.patch_runtime(path)
            for file, key in ((trace.SCHEDULER, "trace_scheduler_sha256"),
                              (trace.CONTROLLER, "trace_controller_sha256")):
                self.assertEqual(sha256((path / file).read_bytes()).hexdigest(), manifest[key])
            tree = ast.parse((path / trace.CONTROLLER).read_text())
            method, = (node for node in ast.walk(tree)
                       if isinstance(node, ast.FunctionDef) and node.name == "_page_transfer")
            env = dict(self.env, STORAGE_BATCH_SIZE=16, PrefetchOperation=object,
                       HiCacheStorageExtraInfo=SimpleNamespace, PrefetchAck=SimpleNamespace,
                       logger=SimpleNamespace(exception=lambda *args: None))
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(trace.CONTROLLER), "exec"), env)
            op = SimpleNamespace(id=4, request_id="real", token_ids=SimpleNamespace(cache_salt="s1"),
                                 prefix_keys=None, hash_value=list(range(35)), host_indices=list(range(35)),
                                 is_terminated=lambda: False)
            for first, delivered in ((16, 35), (3, 3), (None, 0)):
                self.events.clear()

                def transfer(operation, batch, *_):
                    if first is None:
                        raise OSError("simulated backend error")
                    return min(first, len(batch))

                ctrl = SimpleNamespace(page_size=1, _page_transfer_kv_batch=transfer,
                                       storage_stop_event=SimpleNamespace(is_set=lambda: False),
                                       prefetch_sync_queue=Queue())
                self.assertEqual(env["_page_transfer"](ctrl, op), delivered)
                self.assertEqual(ctrl.prefetch_sync_queue.qsize(), 3)
                self.assertEqual(sum(e["completed"] for e in self.events), delivered)
                self.assertEqual([e["offset_pages"] for e in self.events], [0, 16, 32] if first == 16 else [0])
                self.assertTrue(all(e["op_id"] == 4 and e["sid"] == "s1" for e in self.events))


if __name__ == "__main__":
    unittest.main()
