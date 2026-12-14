"""Versioned batch-controller runs. Keep the previous scale.py driver reproducible."""
import argparse
from functools import partial
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import methods  # noqa: E402
import engine as lab  # noqa: E402
import gpu_replay  # noqa: E402
import gpu_suite  # noqa: E402
from p3b_scale import backend, scale, warm  # noqa: E402

CAL_RUNTIME = Path("/var/tmp/agentic-kv-p3b-runtime-762106e-cal-v3")
BATCH_RUNTIME = Path("/var/tmp/agentic-kv-p3b-runtime-762106e-batch-v4")
BASE_CONFIG = scale.EXP / "redesign/gpu/target_gpu.json"
DEMAND_TIMEOUT_US = 120_000_000


async def demand_ready(engine, group, prepare, emit):
    from p3b_scale import active
    # Long queues of demand hits can park a speculative read well beyond
    # the old 10 s action deadline. Keep polling the same operation.
    engine.action_timeout_us = DEMAND_TIMEOUT_US
    return await active.ready(engine, group, prepare, emit)


def parameters(profile, runtime=None, weights=None):
    cfg = json.loads(BASE_CONFIG.read_text())
    if profile:
        data = json.loads(profile.read_text())
        if (not data["calibration_run"].startswith("cal_")
                or data["input_sha256"] != lab.sha(scale.DATA)
                or data["output_tokens"] != 8 or data["batch"] != cfg["batch"]
                or (weights and data["model_sha256"] != weights)
                or (runtime and data["source"]["revision"] != runtime["revision"])):
            raise ValueError("Calibration does not match the active experiment")
        times = data["service_us_by_bucket"]
        if len(times) != 3 or not all(i is None or (type(i) is int and i >= 0) for i in times):
            raise ValueError("Invalid hold times")
        if type(data["page_us"]) is not int or data["page_us"] < 1:
            raise ValueError("Invalid page time")
        cfg.update(page_us=data["page_us"], service_us_by_bucket=times)
    return cfg


def measure(row, args, config, trial):
    folder = args.output / row["run_id"]
    statuses = list(folder.glob("attempt-*/status.json"))
    if any(json.loads(p.read_text())["status"] == "finished" for p in statuses):
        print("Reused", row["run_id"], flush=True)
        return
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="p3b-wave-log-") as stage:
        staged = SimpleNamespace(**{**vars(args), "output": Path(stage)})
        src = Path(stage) / row["run_id"] / "attempt-001"
        try:
            with patch.object(gpu_replay, "trial", trial):
                gpu_suite.attempt(row, staged, config)
        finally:
            if src.exists():
                dst = folder / f"attempt-{1+len(list(folder.glob('attempt-*'))):03}"
                shutil.copytree(src, dst)
        if json.loads((src / "status.json").read_text())["status"] != "finished":
            raise RuntimeError(f"Trial failed, see {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", choices=["cal", "test1", "test2", "test3"], default="test1")
    parser.add_argument("--sizes", nargs="+", type=int, default=[128])
    parser.add_argument("--policies", nargs="+")
    parser.add_argument("--plugin", type=Path, action="append", default=[])
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--demand", action="store_true", help="Order uncommitted storage reads in HiCache")
    parser.add_argument("--pool-pages", type=int, help="Fixed host-page budget, with half as many GPU pages")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--model", type=Path, default=scale.MODEL)
    parser.add_argument("--storage-root", type=Path, default=Path("/mnt/e/tmp/agentic-kv-p3b-scale-storage"))
    args = parser.parse_args()
    cal = args.pack == "cal"
    source = args.source or (CAL_RUNTIME if cal else BATCH_RUNTIME)
    root = HERE / "runs" / ("calibration" if cal else "active")
    names = args.policies or (["A"] if cal else list(backend.PRIMARY))
    policies = {backend.ALIASES.get(s, s): None for s in names}
    if len(policies) != len(names) or not set(policies) <= set(backend.PRIMARY + ("MDD-Exact",)):
        parser.error("Invalid or repeated policy")
    if cal and (set(policies) != {"A"} or args.profile or args.plugin):
        parser.error("The calibration pack is reserved for the native probe")
    if args.pool_pages is not None and (not args.demand or args.pool_pages < 64):
        parser.error("A fixed pool requires --demand and at least 64 host pages")
    if args.demand:
        if cal or args.source or args.plugin or not set(policies) <= set(backend.PRIMARY):
            parser.error("Demand replay requires the pinned runtime and one of the four reference strategies")
        from p3b_scale.demand import install
        root = HERE / "runs/demand"
        args.profile = args.profile or HERE / "calibration/short8.json"
        source = install.build()
        print("Demand runtime", source, flush=True)
    for path in args.plugin:
        if path.stem in (*methods.NAMES, *backend.ALIASES, *policies):
            parser.error("Invalid plugin name")
        policies[path.stem] = path.resolve(strict=True)
    if args.repeat < 1 or min(args.sizes) < 16:
        parser.error("Use a positive repetition number and at least 16 sessions")
    os.environ.update(PYTHONPATH=str(source / "python") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                      PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="python", OMP_NUM_THREADS="2",
                      KV_P3B_L2_TRACE="1" if cal else "0", KV_P3B_CHECK_ROWS="cpu")
    versions = {Path(m.__file__).name: lab.sha(Path(m.__file__))
                for m in (methods, backend, warm, scale, gpu_replay, gpu_suite)}
    versions["runner.py"] = lab.sha(Path(__file__))
    if cal:
        controller, ready = warm.PrimedController, warm.ready
    else:
        from p3b_scale import active
        controller, ready = active.Controller, demand_ready if args.demand else active.ready
        versions["active.py"] = lab.sha(Path(active.__file__))
    manifest = source / "p3b-source.json"
    runtime = json.loads(manifest.read_text()) if not args.dry_run or manifest.exists() else None
    if not args.dry_run and not (args.model / "model.safetensors").is_file():
        raise FileNotFoundError(args.model)
    weights = scale.model_hashes(args.model) if args.model.exists() else {}
    cfg = parameters(args.profile, runtime, weights)
    sessions = json.loads(gzip.decompress(scale.DATA.read_bytes()))["sets"][args.pack]
    for n in args.sizes:
        group = scale.build(sessions, n)
        for sess in group:
            bucket = gpu_replay.bucket(len(sess["turns"][0]["ids"]) // scale.PAGE)
            if cfg["service_us_by_bucket"][bucket] is None:
                raise ValueError(f"No calibrated service time for bucket {bucket}")
        payload = gzip.compress(json.dumps(group).encode(), mtime=0)
        pages = sum(len(s["turns"][0]["ids"]) // scale.PAGE for s in group)
        pack = f"copilot-{args.pack}-{n}-{scale.sha(payload)[:12]}"
        host_pages = args.pool_pages or pages // 2
        opts = SimpleNamespace(
            model_path=args.model, output=root, storage_root=args.storage_root.resolve(),
            frozen=HERE / "inputs", port=30741, context_length=2048, l1_tokens=max(32, host_pages // 2) * scale.PAGE,
            max_running=n, boot_timeout=360, request_timeout=240, batch=cfg["batch"], cache_state="as_written",
            engine_args=["--attention-backend", cfg["attention_backend"], "--sampling-backend", "pytorch",
                         "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph", "--mem-fraction-static", "0.64",
                         "--hicache-storage-prefetch-policy", "wait_complete", "--chunked-prefill-size", "512",
                         "--random-seed", "417", "--weight-loader-disable-mmap", "--disable-overlap-schedule"])
        config = dict(capacity={"scaled": host_pages}, page_us=cfg["page_us"],
                      service_us_by_bucket=cfg["service_us_by_bucket"])
        design = dict(pack=pack, n=n, pages=pages, config=config, l1_tokens=opts.l1_tokens,
                      context=opts.context_length, batch=opts.batch, engine_args=opts.engine_args,
                      model=str(args.model), model_sha256=weights, versions=versions,
                      cache_state=opts.cache_state, storage_root=str(opts.storage_root),
                      initial="ready", dispatch="calibration" if cal else ("demand-v2" if args.demand else "batch-v3"),
                      repeat=args.repeat,
                      calibration=lab.sha(args.profile) if args.profile else "legacy",
                      bundle_sha256=scale.sha(payload), input_sha256=lab.sha(scale.DATA), source=runtime)
        if args.demand:
            design.update(action_timeout_us=DEMAND_TIMEOUT_US, fixed_host_pages=args.pool_pages)
        key = lab.digest(design)[:12]
        if not args.dry_run:
            opts.storage_root.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(opts.storage_root).free < pages * 1835008 + 2**30:
                raise OSError("Insufficient space in the HiCache file pool")
            scale.freeze(opts.frozen / (pack + ".json.gz"), payload)
        for policy, extension in policies.items():
            if args.demand:
                os.environ.update(KV_P3B_POLICY=policy, KV_P3B_PAGE_US=str(config["page_us"]),
                                  KV_P3B_USE_US=str(config["service_us_by_bucket"][0]))
            sources = lab.sources(policy, extension)
            if policy == "TripleKV-Oracle":
                sources["triple.py"] = lab.sha(HERE / "triple.py")
            name = f"{args.pack}_{n}_{key}_{lab.digest(sources)[:12]}_{policy}"
            row = dict(run_id=name, phase="scale", tier="scaled", pack=pack,
                       policy=policy, concurrency=n, restores=n, planner_sha256=sources)
            print(name, "pages", pages, "profile", design["calibration"], flush=True)
            if args.dry_run:
                continue
            scale.freeze(root / name / "design.json", json.dumps(dict(design, row=row), indent=2).encode())
            trial = partial(scale.barrier_trial, controller=partial(controller, extension=extension), readiness=ready)
            measure(row, opts, config, trial)


if __name__ == "__main__":
    main()
