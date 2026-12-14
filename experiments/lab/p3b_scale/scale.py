"""High-contention single-wave diagnostic. Run under the pinned SGLang Linux environment."""
import argparse
import asyncio
import gzip
import hashlib
import json
import os
from pathlib import Path
from functools import partial
import random
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
SOURCE = Path("/var/tmp/agentic-kv-p3b-runtime-762106e-rows-v2-reserve8")
MODEL = Path("/mnt/e/tmp/agentic-kv-p3b-hf/qwen15b")
DATA = HERE.parent / "datasets/holdout/copilot.json.gz"
PAGE = 64


def sha(data):
    return hashlib.sha256(data).hexdigest()


def model_hashes(directory):
    result = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix in (".json", ".txt", ".safetensors"):
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    h.update(block)
            result[path.name] = h.hexdigest()
    return result


def build(sessions, n):
    if len({s["session_id"] for s in sessions[:n]}) != n:
        raise ValueError("Need distinct sessions")
    group = []
    for sess in sessions[:n]:
        sid = sess["session_id"]
        record = sess["records"][0]
        pages = min(16, max(4, round(record["n_pages"] / 64)))
        rng = random.Random(sid)
        prefix = [rng.randrange(100, 15000) for _ in range(pages * PAGE)]
        turns = [dict(ids=prefix + [80] * 8, output=1, gap_us=0),
                 dict(ids=prefix + [81] * 8, output=8, gap_us=record["gap_us"])]
        group.append(dict(sid=sid, turns=turns, source_pages=record["n_pages"]))
    return group


async def barrier_trial(engine, group, policy, delta, uses, batch, emit, prepare=None, *,
                        controller=None, readiness=None):
    from gpu_replay import Controller, Wait, bucket, clock, lcp

    ctl = (controller or Controller)(engine, policy, delta, batch, emit)
    warm = {}
    for sess in group:
        sid, t = sess["sid"], sess["turns"][0]
        _, _, _, output, _ = await engine.generate(sid, t["ids"], t["output"])
        warm[sid] = t["ids"] + output
    if readiness is None:
        await asyncio.sleep(.5)
        initial = {}
        for sid, ids in warm.items():
            gpu, host = await engine.coverage(sid, ids[:len(ids) // PAGE * PAGE])
            initial[sid] = dict(gpu=gpu, host=host)
        if prepare is not None:
            emit("cache_preparation", **await asyncio.to_thread(prepare))
    else:
        initial, free, prep = await readiness(engine, group, prepare, emit)
        ctl.initial = (initial, free)
        emit("cache_preparation", **prep)
    emit("warm_state", coverage=initial)

    # All previous inputs are known, but the planner never receives the next input.
    anchor = clock()
    for sess in group:
        sid = sess["sid"]
        t, nxt = sess["turns"]
        known = len(t["ids"]) // PAGE
        due = anchor + nxt["gap_us"]
        ctl.wait(Wait(sid, t["ids"][:known * PAGE], due, uses[bucket(known)]))
        emit("tool_wait", sid=sid, turn=0, start_us=anchor, due_us=due)

    async def restore(sess):
        sid, t = sess["sid"], sess["turns"][1]
        due = anchor + t["gap_us"]
        await asyncio.sleep(max(0, (due - clock()) / 1e6))
        ctl.arrive(sid)
        sent, first, last, output, meta = await engine.generate(sid, t["ids"], t["output"])
        emit("request", sid=sid, rid=meta["experiment_rid"], turn=1, due_us=due,
             sent_us=sent, first_us=first, last_us=last, input_tokens=len(t["ids"]),
             output_tokens=len(output), actual_lcp_pages=lcp(warm[sid], t["ids"]) // PAGE,
             output_sha=sha(json.dumps(output).encode()),
             meta={k: meta[k] for k in ("cached_tokens", "cached_tokens_details",
                   "e2e_latency", "queue_time", "completion_tokens", "finish_reason") if k in meta})
        emit("session_end", sid=sid, jct_us=last - anchor)

    background = asyncio.create_task(ctl.run())
    try:
        results = await asyncio.gather(*(restore(s) for s in group), return_exceptions=True)
        bad = [(s["sid"], str(e)) for s, e in zip(group, results) if isinstance(e, BaseException)]
        for sid, err in bad:
            emit("request_failure", sid=sid, error=err)
    finally:
        ctl.stop = True
        ctl.changed.set()
        await background
    emit("trial_end", request_failures=len(bad), control_errors=ctl.errors,
         missed_snapshot_ticks=ctl.missed_snapshots)
    return not bad


def freeze(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Drift in {path}")
    else:
        path.write_bytes(data)


def main():
    sys.path.insert(0, str(HERE.parent))
    import engine as lab
    import methods
    from p3b_scale import backend, warm

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=[64, 128])
    p.add_argument("--pack", choices=["test1", "test2", "test3"], default="test1")
    p.add_argument("--policies", nargs="+", default=backend.PRIMARY)
    p.add_argument("--plugin", type=Path, action="append", default=[],
                   help="Append an independent lab decide(jobs, capacity, delta) policy")
    p.add_argument("--storage-root", type=Path, default=Path("/mnt/e/tmp/agentic-kv-p3b-scale-storage"))
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--port", type=int, default=30741)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--poll", action="store_true", help="Diagnostic with live first poll and no L3 readiness barrier")
    args = p.parse_args()
    names = [backend.ALIASES.get(key, key) for key in args.policies]
    if any(key not in (*backend.PRIMARY, "MDD-Exact") for key in names) or len(set(names)) != len(names):
        p.error("Expected unique Native, TripleKV, MDD, Ours or MDD-Exact policies")
    extensions: dict[str, Path] = {}
    for path in args.plugin:
        if path.stem in (*methods.NAMES, *backend.ALIASES, *extensions):
            p.error(f"Reserved or duplicate plugin name {path.stem}")
        extensions[path.stem] = path.resolve(strict=True)
    if not args.dry_run and not (args.model / "model.safetensors").is_file():
        p.error("Local model weights required")
    os.environ.update(PYTHONPATH=str(args.source / "python") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                      PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="python", OMP_NUM_THREADS="2",
                      KV_P3B_L2_TRACE="0", KV_P3B_CHECK_ROWS="cpu")
    import gpu_replay
    import gpu_suite
    import paper_policies

    sessions = json.loads(gzip.decompress(DATA.read_bytes()))["sets"][args.pack]
    model_files = model_hashes(args.model) if args.model.is_dir() else {}
    cfg = json.loads((EXP / "redesign/gpu/target_gpu.json").read_text())
    versions = {Path(m.__file__).name: sha(Path(m.__file__).read_bytes())
                for m in (gpu_replay, gpu_suite, methods, backend, paper_policies)}
    versions["scale.py"] = sha(Path(__file__).read_bytes())
    if not args.poll:
        versions["warm.py"] = lab.sha(Path(warm.__file__))
    for n in args.sizes:
        if n < 16:
            p.error("Use at least 16 sessions")
        group = build(sessions, n)
        payload = gzip.compress(json.dumps(group).encode(), mtime=0)
        pages = sum(len(s["turns"][0]["ids"]) // PAGE for s in group)
        host = pages // 2
        l1 = max(32, pages // 4) * PAGE
        if host <= l1 // PAGE:
            raise ValueError("Host pool must exceed the GPU pool")
        pack = f"copilot-{args.pack}-{n}-{sha(payload)[:12]}"
        a = SimpleNamespace(
            model_path=args.model, output=HERE / "runs", storage_root=args.storage_root.resolve(),
            frozen=HERE / "inputs", port=args.port, context_length=2048,
            l1_tokens=l1, max_running=n, boot_timeout=360, request_timeout=240, batch=cfg["batch"],
            cache_state="as_written", engine_args=[
                "--attention-backend", cfg["attention_backend"], "--sampling-backend", "pytorch",
                "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph", "--mem-fraction-static", "0.64",
                "--hicache-storage-prefetch-policy", "wait_complete", "--chunked-prefill-size", "512",
                "--random-seed", "417", "--weight-loader-disable-mmap", "--disable-overlap-schedule"])
        config = dict(capacity={"scaled": host}, page_us=cfg["page_us"],
                      service_us_by_bucket=cfg["service_us_by_bucket"])
        runtime = args.source / "p3b-source.json"
        design = dict(pack=pack, n=n, pages=pages, config=config, l1_tokens=l1, context=a.context_length,
                      batch=a.batch, engine_args=a.engine_args, model=str(a.model_path),
                      model_sha256=model_files, versions=versions,
                      cache_state=a.cache_state, storage_root=str(a.storage_root),
                      initial="poll" if args.poll else "ready", dispatch="overlap-v1",
                      bundle_sha256=sha(payload), input_sha256=sha(DATA.read_bytes()),
                      source=json.loads(runtime.read_text()) if runtime.is_file() or not args.dry_run else None)
        key = sha(json.dumps(design, sort_keys=True).encode())[:12]
        if not args.dry_run:
            a.storage_root.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(a.storage_root).free < pages * 1835008 + 2**30:
                raise OSError("Insufficient space in the HiCache file pool")
            freeze(a.frozen / (pack + ".json.gz"), payload)
        for policy in [*names, *extensions]:
            extension = extensions.get(policy)
            sources = lab.sources(policy, extension)
            if policy == "TripleKV-Oracle":
                sources["triple.py"] = lab.sha(HERE / "triple.py")
            policy_key = sha(json.dumps(sources, sort_keys=True).encode())[:12]
            run_id = f"{args.pack}_{n}_{key}_{policy_key}_{policy}"
            row = dict(run_id=run_id, phase="scale", tier="scaled", pack=pack,
                       policy=policy, concurrency=n, restores=n, planner_sha256=sources)
            run = a.output / run_id
            print(run_id, "pages", pages, "L1", l1 // PAGE, "L2 requested", host, flush=True)
            if args.dry_run:
                continue
            freeze(run / "design.json", json.dumps(dict(design, row=row), indent=2).encode())
            prior = sorted(run.glob("attempt-*/status.json"))
            if any(json.loads(f.read_text())["status"] == "finished" for f in prior):
                print("Reused", run_id, flush=True)
                continue
            # Line-buffered logs on a mounted Windows drive would charge filesystem
            # bridge latency to each observation. Copy intact attempts after timing.
            factory = partial(backend.Controller if args.poll else warm.PrimedController, extension=extension)
            trial = partial(barrier_trial, controller=factory, readiness=None if args.poll else warm.ready)
            with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="p3b-wave-log-") as stage:
                staged = SimpleNamespace(**{**vars(a), "output": Path(stage)})
                try:
                    with patch.object(gpu_replay, "trial", trial):
                        gpu_suite.attempt(row, staged, config)
                finally:
                    folder = Path(stage) / run_id / "attempt-001"
                    if folder.exists():
                        ix = 1
                        while (run / f"attempt-{ix:03}").exists():
                            ix += 1
                        shutil.copytree(folder, run / f"attempt-{ix:03}")
            results = [json.loads(f.read_text()) for f in run.glob("attempt-*/status.json")]
            if not any(status["status"] == "finished" for status in results):
                raise RuntimeError(f"Trial failed, see {run}")


if __name__ == "__main__":
    main()
