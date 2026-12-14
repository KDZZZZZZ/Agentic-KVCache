"""One isolated server and blank storage root per P3 attempt."""
import asyncio
import hashlib
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from unified.protocols.baseline import LAB, engine
from unified.protocols.copilot import PAGE
from unified.protocols.trial import write
from .chain_client import generate
from .owner import clock
from .prepare import verify


def http_session(size):
    import aiohttp
    # The pinned server closes idle connections after 5 s. Expire them here
    # first so a later tool return cannot race a stale, non-idempotent POST.
    pool = aiohttp.TCPConnector(limit=size + 16, limit_per_host=0, keepalive_timeout=2)
    return aiohttp.ClientSession(connector=pool, timeout=aiohttp.ClientTimeout(total=360))


def model_hashes(root):
    if not list(root.glob("*.safetensors")) or not (root / "config.json").exists():
        raise ValueError("expected local model with configuration and weights")
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in (".safetensors", ".json", ".model", ".txt", ".py"):
            with path.open("rb") as stream:
                result[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def preflight(settings):
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("P3 requires exactly one visible CUDA GPU. No CPU substitution.")
    return dict(runtime=verify(settings["runtime"]), model=model_hashes(settings["model"]),
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch=str(torch.__version__),
                driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                "--format=csv,noheader"], text=True).strip(),
                packages=sorted((d.metadata["Name"] or "") + "==" + d.version
                                for d in importlib.metadata.distributions()),
                storage=str(settings["storage"].resolve()))


def command(group, model, port):
    chain = "turns" in group
    limit = group.get("max_running", 16 if chain else group["size"])
    # The pinned allocator floors the ratio and adds a padding page. Target
    # the requested physical capacity exactly in the fixed-tier chain protocol.
    ratio = (group["host"] - (0.5 if chain else 0)) / group["gpu"]
    return [sys.executable, "-B", "-m", "sglang.launch_server", "--model-path", str(model),
            "--host", "127.0.0.1", "--port", str(port), "--tp-size", "1", "--dtype", "bfloat16",
            "--page-size", str(PAGE), "--context-length", "2048",
            "--max-total-tokens", str(group["gpu"] * PAGE), "--max-running-requests", str(limit),
            "--enable-hierarchical-cache", "--hicache-storage-backend", "file",
            "--hicache-ratio", str(ratio), "--hicache-io-backend", "direct",
            "--hicache-mem-layout", "page_first_direct", "--hicache-write-policy", "write_through",
            "--radix-eviction-policy", "lru", "--hicache-storage-prefetch-policy", "wait_complete",
            # Keep radix caching and identical token outputs across different batch orders.
            "--attention-backend", "triton", "--enable-deterministic-inference", "--sampling-backend", "pytorch",
            "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph", "--mem-fraction-static", "0.64",
            "--chunked-prefill-size", "2048" if chain else "512", "--random-seed", "417", "--disable-overlap-schedule",
            "--weight-loader-disable-mmap", "--enable-cache-report", "--skip-tokenizer-init",
            "--kv-control-config", json.dumps(dict(namespace="kv-replay-v1", engine_id="one"))]


async def wait_marker(dest, server, name):
    deadline = clock() + 180000000
    while not (dest / name).exists():
        if server.poll() is not None or clock() > deadline:
            raise RuntimeError(f"owner unavailable at {name}, inspect server.log")
        await asyncio.sleep(.002)
    return json.loads((dest / name).read_text())


async def run_wave(url, group, dest, server):
    async def warmup(entry):
        rid = "warm-" + entry["key"]
        body = dict(rid=rid, input_ids=entry["prefix"] + [80] * 8,
                    cache_salt=entry["sid"], stream=False,
                    sampling_params=dict(temperature=0, ignore_eos=True, max_new_tokens=1))
        sent = clock()
        async with client.post(url + "/generate", json=body) as response:
            response.raise_for_status()
            payload = await response.json()
        meta, ids = payload["meta_info"], payload["output_ids"]
        if (len(ids) != 1 or meta["completion_tokens"] != 1
                or not meta.get("finish_reason") or meta.get("id", rid) != rid):
            raise RuntimeError(f"incomplete output for {rid}")
        return dict(rid=rid, sent=sent, finished=clock(), ids=ids)

    async with http_session(group["size"]) as client:
        warm = [await warmup(entry) for entry in group["sessions"]]
        (dest / "armed").touch(exist_ok=False)
        barrier = await wait_marker(dest, server, "barrier.json")
        replies = await asyncio.gather(*(
            generate(client, url, "restore-" + r["key"], r["prefix"] + [81] * 8, r["sid"], barrier["anchor"] + r["due"])
            for r in group["sessions"]))
        await wait_marker(dest, server, "drained.json")
    outputs = engine.digest({r["rid"]: r["ids"] for r in warm + list(replies)})
    write(dest / "requests.json", dict(barrier=barrier, warm=warm, replies=replies, output_sha256=outputs))


def physical(group, spec, kernel, settings, dest):
    dest = dest.resolve()
    port, root = settings["port"], settings["runtime"]
    if verify(root) != spec["engine"]["runtime"]:
        raise ValueError("runtime changed")
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
    url = f"http://127.0.0.1:{port}"
    args = command(group, settings["model"], port)
    cfg = dest / "owner.json"
    write(cfg, dict(group=group, policy=spec["policy"], kernel=str(kernel) if kernel else None,
                    reclaim=spec.get("reclaim", "plan")))
    write(dest / "command.json", args)
    with tempfile.TemporaryDirectory(dir=settings["storage"], prefix="unified-kv-") as files:
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", UNIFIED_KV_CONFIG=str(cfg),
                   OMP_NUM_THREADS="2", SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=files,
                   SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="python", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=os.pathsep.join([str(LAB), str(root / "python"), os.getenv("PYTHONPATH", "")]))
        for key in ("SGLANG_TEST_HICACHE_BACKEND_RANDOM_DELAY", "SGLANG_TEST_HICACHE_BACKEND_RANDOM_FAILURE"):
            env.pop(key, None)
        with (dest / "server.log").open("w") as log:
            proc = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    cwd=dest, start_new_session=True)
            try:
                deadline = time.monotonic() + 420
                while True:
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("server failed to start, inspect server.log")
                    try:
                        with urllib.request.urlopen(url + "/health", timeout=2) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        time.sleep(.5)
                from .chain_client import run_chain
                run = run_chain if "turns" in group else run_wave
                asyncio.run(run(url, group, dest, proc))
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
