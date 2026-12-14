"""Independent client chains. Only completed calls notify the scheduler."""
import asyncio
from contextlib import contextmanager
import hashlib
import json
import socket
from time import monotonic_ns

from unified.protocols.baseline import engine
from unified.protocols.trial import write


def clock():
    return monotonic_ns() // 1000


def address(dest):
    # Linux abstract namespace avoids path-length limits and WSL mounted files.
    return b"\0kv-" + hashlib.sha256(str(dest.resolve()).encode()).digest()


def listen(dest):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.setblocking(False)
    sock.bind(address(dest))
    return sock


def receipts(sock):
    while True:
        try:
            data = sock.recv(256)
        except BlockingIOError:
            return
        key, turn, finished = json.loads(data)
        yield key, turn, finished


@contextmanager
def sender(dest):
    loop = asyncio.get_running_loop()
    lock = asyncio.Lock()
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.setblocking(False)
        sock.connect(address(dest))

        async def send(key, turn, finished):
            # Only one writer may wait on the descriptor when the kernel queue fills.
            async with lock, asyncio.timeout(30):
                await loop.sock_sendall(sock, json.dumps([key, turn, finished]).encode())

        yield send


async def tokens(lines, rid):
    """Pinned SGLang emits cumulative output_ids and a separate [DONE] line."""
    first = finished = None
    ids: list[int] = []
    meta: dict = {}
    async for line in lines:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            reason = meta.get("finish_reason") or {}
            if len(ids) == 8 and meta.get("completion_tokens") == 8 and reason.get("type") == "length":
                return first, finished, ids
            break
        received = clock()
        row = json.loads(payload)
        if "error" in row:
            raise RuntimeError(f"{rid}: {row['error']}")
        chunk, meta = row["output_ids"], row["meta_info"]
        if meta.get("id") != rid or len(chunk) > 8 or chunk[:len(ids)] != ids:
            raise RuntimeError(f"unexpected cumulative output for {rid}")
        if len(chunk) > len(ids):
            first = received if first is None else first
            finished, ids = received, chunk
    raise RuntimeError(f"incomplete stream for {rid}")


async def generate(client, url, rid, inputs, sid, due):
    body = dict(rid=rid, input_ids=inputs, cache_salt=sid, stream=True,
                sampling_params=dict(temperature=0, ignore_eos=True, max_new_tokens=8))
    while (remaining := due - clock()) > 0:
        await asyncio.sleep(remaining / 1e6)
    sent = clock()
    async with client.post(url + "/generate", json=body) as response:
        response.raise_for_status()
        first, finished, ids = await tokens(response.content, rid)
    return dict(rid=rid, due=due, sent=sent, first=first, finished=finished, ids=ids)


async def session(client, url, row, due, send):
    replies = []
    for turn in range(7):
        reply = await generate(client, url, f"chain-{row['key']}-{turn}", row["inputs"][turn], row["sid"], due)
        replies.append(reply)
        if turn < 6:
            due = reply["finished"] + row["gaps"][turn]
            await send(row["key"], turn, reply["finished"])
    return replies


async def run_chain(url, group, dest, server):
    from .client import http_session, wait_marker

    async with http_session(group["size"]) as client:
        (dest / "armed").touch(exist_ok=False)
        barrier = await wait_marker(dest, server, "barrier.json")
        with sender(dest) as send:
            async with asyncio.TaskGroup() as tasks:
                chains = [tasks.create_task(session(client, url, row, barrier["anchor"], send))
                          for row in group["sessions"]]
        await wait_marker(dest, server, "drained.json")
    replies = [reply for task in chains for reply in task.result()]
    outputs = engine.digest({r["rid"]: r["ids"] for r in replies})
    write(dest / "requests.json", dict(barrier=barrier, replies=replies, output_sha256=outputs))
