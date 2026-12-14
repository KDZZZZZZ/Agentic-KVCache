import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from unified.backends.sglang import chain_client as chain
from unified.backends.sglang import client as wave
from unified.backends.sglang.client import http_session


def frame(ids, final=False, rid="r"):
    meta = dict(id=rid, completion_tokens=len(ids), finish_reason={"type": "length"} if final else None)
    return b"data: " + json.dumps(dict(output_ids=ids, meta_info=meta)).encode() + b"\n\n"


def stream(*chunks):
    reader = asyncio.StreamReader()
    for chunk in chunks:
        reader.feed_data(chunk)
    reader.feed_eof()
    return reader


DONE = b"data: [DONE]\n\n"


class ChainClient(unittest.IsolatedAsyncioTestCase):
    async def test_wave_streams_only_restores(self):
        row = dict(key="s0", sid="a", prefix=[12], due=7)
        warm, recovery = MagicMock(), MagicMock()
        warm.json = AsyncMock(return_value=dict(output_ids=[1], meta_info=dict(completion_tokens=1,
                                                                              finish_reason="length")))
        recovery.content = stream(frame([1], rid="restore-s0"), frame([1]*8, True, "restore-s0") + DONE)
        client = MagicMock()
        client.post.return_value.__aenter__.side_effect = [warm, recovery]
        with tempfile.TemporaryDirectory() as tmp, patch.object(wave, "http_session") as factory, \
                patch.object(wave, "wait_marker", AsyncMock(return_value={"anchor": 100})), \
                patch.object(chain, "clock", side_effect=[107, 108, 110, 130]), patch.object(wave, "clock", return_value=3):
            factory.return_value.__aenter__.return_value = client
            await wave.run_wave("", dict(size=1, sessions=[row]), Path(tmp), None)
            reply = json.loads((Path(tmp) / "requests.json").read_text())["replies"][0]
        self.assertEqual([c.kwargs["json"]["stream"] for c in client.post.call_args_list], [False, True])
        self.assertEqual([reply[k] for k in ("due", "sent", "first", "finished")], [107, 108, 110, 130])

    async def test_connection_pool_outlives_no_server_socket(self):
        try:
            import aiohttp
        except ImportError:
            self.skipTest("requires aiohttp")
        with patch.object(aiohttp, "TCPConnector", wraps=aiohttp.TCPConnector) as factory:
            async with http_session(256) as client:
                self.assertGreaterEqual(client.connector.limit, 256)
                self.assertLess(factory.call_args.kwargs["keepalive_timeout"], 5)

    async def test_split_and_coalesced_cumulative_output(self):
        ids = list(range(8))
        start = frame(ids[:1])
        reader = stream(start[:8], start[8:] + frame(ids[:1]), frame(ids), frame(ids, True) + DONE)
        with patch.object(chain, "clock", side_effect=[10, 20, 30, 40]):
            self.assertEqual(await chain.tokens(reader, "r"), (10, 30, ids))

    async def test_reject_broken_streams(self):
        full = frame([1] * 8, True)
        for body in (b'data: {"error": "failed"}\n\n' + DONE, full, frame([1], True) + DONE,
                     frame([2]) + full + DONE, frame([1] * 8) + DONE,
                     full.replace(b"length", b"abort") + DONE, frame([1] * 8, True, "wrong") + DONE):
            with self.subTest(body=body), self.assertRaises(RuntimeError):
                await chain.tokens(stream(body), "r")

    async def test_follow_last_token_without_round_barrier(self):
        entry = dict(key="s0", sid="salt", inputs=[[i] for i in range(7)], gaps=[7] * 6)
        rows = [dict(rid=f"chain-s0-{t}", finished=100 + t * 100) for t in range(7)]
        send = AsyncMock()
        with patch.object(chain, "generate", new=AsyncMock(side_effect=rows)) as generate:
            replies = await chain.session(None, "", entry, 42, send)
        self.assertEqual(replies, rows)
        self.assertEqual([c.args[-1] for c in generate.await_args_list], [42, 107, 207, 307, 407, 507, 607])
        self.assertEqual([c.args for c in send.await_args_list], [("s0", t, 100 + t * 100) for t in range(6)])

    @unittest.skipUnless(sys.platform == "linux", "Linux abstract sockets")
    async def test_receipts_survive_queue_backpressure(self):
        with tempfile.TemporaryDirectory() as tmp, chain.listen(Path(tmp)) as receiver:
            self.assertEqual(list(chain.receipts(receiver)), [])
            with chain.sender(Path(tmp)) as send:
                tasks = [asyncio.create_task(send(f"s{i}", 2, 500 + i)) for i in range(64)]
                await asyncio.sleep(.01)
                seen: list[tuple[str, int, int]] = []
                async with asyncio.timeout(3):
                    while len(seen) < len(tasks):
                        seen.extend(chain.receipts(receiver))
                        await asyncio.sleep(.001)
                    await asyncio.gather(*tasks)
                self.assertCountEqual(seen, [(f"s{i}", 2, 500 + i) for i in range(64)])
                self.assertEqual(list(chain.receipts(receiver)), [])
