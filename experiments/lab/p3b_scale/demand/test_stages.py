"""Corruptions of client, engine and server cross-checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from p3b_scale.demand import stages


def fixture(path, n=2):
    client = [dict(event="client_pools", inference_limit=n + 8, control_limit=2 * n + 8,
                   aiohttp_version="3.x", at_us=1),
              dict(event="discovery", context=dict(namespace="fixture"))]
    engine, sessions, lines = [], [], []
    wave = dict(n=n, dispatch="demand-v4", sum_return_first_us=n * 70)
    for warm in (True, False):
        for i in range(n):
            sid = str(i)
            rid = ("warm" if warm else "timed") + sid
            at = 100 if warm else 1000
            engine.extend([
                dict(event="p3b_enqueue", rid=rid, sid=stages.cache_salt("fixture", sid), entry_ns=(at + 40) * 1000),
                dict(event="p3b_admit", rid=rid, admit_ns=(at + 60) * 1000),
                dict(event="request_kv_released", rid=rid, at_ns=(at + 100) * 1000)])
            if not warm:
                client.append(dict(event="tool_wait", sid=sid, start_us=at, due_us=at + 10))
            client.append(dict(event="client_transport", rid=rid, sid=sid, sent_us=at + 20,
                               request_start_us=at + 22, headers_sent_us=at + 30, at_us=at + 120,
                               queued_start_us=None, queued_end_us=None, queue_count=0, queue_us=0,
                               create_start_us=at + 23 if warm else None, create_end_us=at + 25 if warm else None,
                               reuse_us=None if warm else at + 26))
            if not warm:
                client.append(dict(event="request", rid=rid, sid=sid, due_us=at + 10, sent_us=at + 20,
                                   first_us=at + 80, last_us=at + 110, output_tokens=8, at_us=at + 121))
                sessions.append(dict(session=i, return_first_us=70))
            lines.append(f"ReqTimeStats(rid={rid}, input_len=20, output_len={1 if warm else 8}, attempts=0): "
                         f"queue_duration=0.02ms, forward_duration={1.25 if warm else 2.5}ms")
    client.append(dict(event="client_control_summary", requests=5, queued_requests=0, queue_count=0,
                       sum_queue_us=0, max_queue_us=0, open_queued=0, at_us=1200))
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return client, engine, wave, sessions, path


class StagesTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "server.log"

    def test_concurrency_and_decomposition(self):
        args = fixture(self.path, 101)
        stages.audit(*args)
        wave, records = args[2:4]
        self.assertTrue(wave["engine_over_100"])
        for field in ("peak_client_inflight", "peak_engine_inflight", "peak_http_inflight",
                      "peak_admitted_inflight", "warm_forward_count"):
            self.assertEqual(wave[field], 101)
        self.assertEqual(wave["sum_warm_forward_us"], 101 * 1250)
        self.assertEqual(wave["sum_stage_ttft_us"], 101 * 70)
        self.assertNotIn("first_client_end_us", wave)
        self.assertNotIn("first_engine_end_us", wave)
        self.assertEqual(records[0]["headers_sent_us"], 30)
        self.assertEqual([records[0][k] for k in stages.PARTS], [10, 20, 10, 10, 20, 20])

    def test_historical_does_not_impute_header_or_pool_time(self):
        args = fixture(self.path)
        args[0][:] = [e for e in args[0] if not e["event"].startswith("client_")]
        args[2]["dispatch"] = "demand-v3"
        stages.audit(*args)
        self.assertEqual(args[2]["sum_sent_enqueue_us"], 40)
        self.assertIsNone(args[2]["sum_sent_headers_us"])
        self.assertIsNone(args[2]["peak_http_inflight"])
        self.assertIsNone(args[3][0]["connector_queue_us"])
        args[2]["dispatch"] = "demand-v4"
        with self.assertRaisesRegex(ValueError, "pool event"):
            stages.audit(*args)

    def test_requeue_after_first_token(self):
        args = fixture(self.path, 1)
        events = args[1]
        events.extend([dict(events[-3], entry_ns=1085000), dict(events[-2], admit_ns=1090000)])
        stages.audit(*args)
        self.assertEqual(args[3][0]["first_admit_us"], 60)
        self.assertEqual(args[2]["sum_stage_ttft_us"], 70)

    def test_malformed_transport_and_queue_events(self):
        for event, change in [
                ("client_pools", dict(inference_limit=100)),
                ("client_control_summary", dict(open_queued=1)),
                ("client_control_summary", dict(queued_requests=1)),
                ("client_transport", dict(queue_count=1)),
                ("client_transport", dict(request_start_us=0)),
                ("client_transport", dict(create_end_us=None)),
                ("client_transport", dict(sid="unknown")),
                ("client_transport", dict(headers_sent_us=149))]:
            with self.subTest(event=event, change=change), self.assertRaises(ValueError):
                args = fixture(self.path)
                next(e for e in args[0] if e["event"] == event).update(change)
                stages.audit(*args)

    def test_duplicate_or_missing(self):
        for group, kind in [(0, "client_transport"), (0, "client_pools"), (0, "client_control_summary"),
                            (1, "request_kv_released"), (1, "p3b_enqueue")]:
            for duplicate in (True, False):
                with self.subTest(kind=kind, duplicate=duplicate), self.assertRaises(ValueError):
                    args = fixture(self.path)
                    stream = args[group]
                    row = next(e for e in stream if e["event"] == kind)
                    if duplicate:
                        stream.append(row)
                    else:
                        stream.remove(row)
                    stages.audit(*args)

    def test_server_log_must_match_by_request_id(self):
        for duplicate in (True, False):
            with self.subTest(duplicate=duplicate), self.assertRaisesRegex(ValueError, "server forward"):
                args = fixture(self.path)
                lines = self.path.read_text().splitlines()
                self.path.write_text("\n".join(lines + lines[:1] if duplicate else lines[1:]))
                stages.audit(*args)
