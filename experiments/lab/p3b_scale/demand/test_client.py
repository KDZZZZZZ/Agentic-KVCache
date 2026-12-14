"""Exercise real local aiohttp connectors, without an inference engine."""
import asyncio
import gzip
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aiohttp import web

from p3b_scale.demand import client


class ClientTest(unittest.IsolatedAsyncioTestCase):
    concurrency = 104

    async def asyncSetUp(self):
        self.full = asyncio.Event()
        self.release = asyncio.Event()
        self.received: dict[str, str] = {}
        self.blocked = 0
        app = web.Application()
        app.router.add_get("/server_info", self.info)
        app.router.add_get("/v1/kv/capabilities", self.caps)
        app.router.add_post("/v1/kv/control", self.control)
        app.router.add_post("/generate", self.generate)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        await web.SockSite(runner, sock, backlog=512).start()
        self.url = f"http://127.0.0.1:{sock.getsockname()[1]}"

    async def info(self, request):
        return web.json_response({"incremental_streaming_output": False})

    async def caps(self, request):
        return web.json_response(dict(tp_size=1, engine_id="one", engine_epoch="1", namespace="test",
                                      experiment_pool=dict(host_tokens=1024),
                                      public_protocol=dict(storage_backend="file", prefix=dict(page_size=64),
                                                           actions=["sglang.pin", "sglang.prefetch", "sglang.demote"])))

    async def control(self, request):
        data = await request.json()
        return web.json_response(dict(kind=data["kind"], items=[]))

    async def generate(self, request):
        body = await request.json()
        sid = body["cache_salt"]
        self.received[body["rid"]] = sid
        if sid.startswith("during-"):
            self.blocked += 1
            if self.blocked == self.concurrency + 8:
                self.full.set()
            await self.release.wait()
        data = dict(output_ids=[42], meta_info=dict(completion_tokens=1, finish_reason="length"))
        return web.Response(text="data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n",
                            content_type="text/event-stream")

    async def test_independent_control_when_more_than_100_requests_hold_inference_slots(self):
        n = self.concurrency
        observed = {}
        probed = []

        async def probe(engine):
            probed.append(engine.page)

        async def trial(engine, group, policy, page_us, use_us, batch, emit, prepare):
            self.assertEqual((len(group), policy, page_us, use_us, batch, prepare), (n, "Ours", 5, [8], 16, "warm"))
            self.assertIsNot(engine.http.connector, engine._control.http.connector)
            self.assertEqual(engine.http.connector.limit, n + 8)
            self.assertEqual(engine._control.http.connector.limit, 2 * n + 8)

            async def call(sid):
                sent, first, last, output, meta = await engine.generate(sid, [1, 2], 1)
                self.assertEqual(output, [42])
                self.assertEqual(first, last)
                observed[meta["experiment_rid"]] = (sid, sent, first)

            await call("warm")
            await call("warm-again")
            # Saturate all inference slots and deliberately queue one extra
            # request. Control must still make progress before any generate ends.
            tasks = [asyncio.create_task(call(f"during-{i}")) for i in range(n + 9)]
            try:
                await asyncio.wait_for(self.full.wait(), timeout=10)
                ping = await asyncio.wait_for(engine.control("ping"), timeout=3)
                self.assertEqual(ping["kind"], "ping")
                self.assertTrue(all(not t.done() for t in tasks))
                samples = await asyncio.gather(*(engine.coverage(str(i), [1] * 64) for i in range(n)))
                self.assertEqual(samples, [[[], []]] * n)
            finally:
                self.release.set()
                await asyncio.gather(*tasks)
            return True

        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(concurrency=n, bundle=Path(tmp) / "bundle.gz", log=Path(tmp) / "client.jsonl",
                                   policy="Ours", page_us=5, use_us=[8], batch=16, timeout=30,
                                   protocol_probe=probe, prepare="warm", url=self.url)
            with gzip.open(args.bundle, "wt") as stream:
                json.dump(list(range(n + 1)), stream)
            with patch.object(client.gpu_replay, "trial", trial):
                self.assertTrue(await client.live(args))
            events = list(map(json.loads, args.log.read_text().splitlines()))
        self.assertEqual(probed, [64])
        self.assertEqual([e["event"] for e in events[:3]], ["arguments", "client_pools", "discovery"])
        self.assertEqual(events[-1]["event"], "client_control_summary")
        self.assertEqual(events[-1]["requests"], 2 * n + 3)
        self.assertEqual(events[-1]["queue_count"], 0)
        self.assertEqual(events[-1]["open_queued"], 0)
        rows = [e for e in events if e["event"] == "client_transport"]
        self.assertEqual(len(rows), n + 11)
        self.assertEqual({r["rid"]: r["sid"] for r in rows}, self.received)
        self.assertIsNotNone(rows[1]["reuse_us"])
        self.assertEqual(sum(r["queue_count"] > 0 for r in rows), 1)
        for row in rows:
            sid, sent, first = observed[row["rid"]]
            self.assertEqual((row["sid"], row["sent_us"]), (sid, sent))
            timeline = [sent, row["request_start_us"]]
            if row["queue_count"]:
                timeline.extend([row["queued_start_us"], row["queued_end_us"]])
                self.assertGreater(row["queue_us"], 0)
            else:
                self.assertEqual((row["queued_start_us"], row["queued_end_us"], row["queue_us"]), (None, None, 0))
            if row["reuse_us"] is not None:
                timeline.append(row["reuse_us"])
                self.assertIsNone(row["create_start_us"])
            else:
                timeline.extend([row["create_start_us"], row["create_end_us"]])
            timeline.extend([row["headers_sent_us"], first, row["at_us"]])
            self.assertEqual(timeline, sorted(timeline))

    async def test_stale_warmup_connections_are_not_reused(self):
        async def trial(engine, *args):
            await engine.generate("warm", [1], 1)
            await asyncio.sleep(client.IDLE_SECONDS + .1)
            await engine.generate("timed", [1], 1)

        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(concurrency=1, bundle=Path(tmp) / "bundle.gz", log=Path(tmp) / "client.jsonl",
                                   policy="Ours", page_us=5, use_us=[8], batch=16, timeout=30, url=self.url)
            with gzip.open(args.bundle, "wt") as stream:
                json.dump([0], stream)
            with patch.object(client.gpu_replay, "trial", trial):
                await client.live(args)
            events = list(map(json.loads, args.log.read_text().splitlines()))
            timed = next(e for e in events if e.get("sid") == "timed")
            self.assertIsNone(timed["reuse_us"])
            self.assertIsNotNone(timed["create_end_us"])
