"""Run the common page-granular owner on measured, frozen Copilot waves."""
import argparse
import asyncio
from functools import partial
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SCALE = HERE.parent
sys.path.insert(0, str(SCALE.parent))
from p3b_scale import runner, active, backend, scale  # noqa: E402
from p3b_scale.demand import cachewise, extend, install, window  # noqa: E402
from gpu_replay import clock, extent  # noqa: E402
import engine as lab  # noqa: E402
import methods  # noqa: E402

OUT = SCALE / "runs/joint"


def capacity(jobs, free, pool):
    # The duplicate L1 copies, allocations in flight and active users do not
    # constitute free L2. Re-measure instead of assuming permanent occupancy.
    visible = sum(j[1] for j in jobs) + free
    if free < 0 or visible > pool or max(j[0] for j in jobs) > pool:
        raise ValueError("Invalid host accounting")
    return max(visible, max(j[0] for j in jobs))


def retention(p, projection, seen, page):
    keep = projection["priority"] if projection is not None else p.keep
    return [(seen[i][0].sid, (seen[i][1] + keep[i]) * page if keep[i] else 0, seen[i][0].due)
            for i in p.order]


class Resident(active.Controller):
    """Use a single lightweight owner update, with no asynchronous claim queue."""
    def __init__(self, engine, policy, delta, batch, emit, *, native=None):
        super().__init__(engine, policy, delta, batch, emit)
        self.native = native if policy in ("Ours", "MDD-Base") else None
        if policy == "CacheWise":
            self.triple = cachewise.CacheWiseAdapter(delta, batch)

    async def tick(self):
        if not self.pending:
            return
        coverage, free, busy = await self.observe()
        page, now = self.e.page, clock()
        jobs, seen = [], []
        for sid, w in self.pending.items():
            if sid in busy:
                continue
            device, host = coverage[sid]["gpu"], coverage[sid]["host"]
            total = len(w.ids) // page
            if self.triple:
                self.triple.observe(sid, device, host, w.due, now, page, pages=total)
            g = extent(device) // page
            if total > g:
                hot = max(0, min(total, extent(device + host) // page) - g)
                jobs.append((total - g, hot, max(0, w.due - now), w.use))
                seen.append((w, g, extent(host) // page))
        self.emit("snapshot", pending=len(self.pending), jobs=len(jobs), free=free, unavailable=len(busy),
                  missing=sum(n > r for n, r, _, _ in jobs))
        if self.name == "A" or not jobs:
            self.hot_key = None
            return
        sids = [w.sid for w, _, _ in seen]
        cap = capacity(jobs, free, self.e.capacity)
        start = clock()
        projection = self.triple.decide(sids, jobs, free, now) if self.triple else None
        hot_key = self.settled(seen, jobs, busy, projection, free)
        if self.name == "CacheWise" and not busy and all(n == r and w for n, r, w, _ in jobs):
            hot_key = (free, tuple(projection["priority"]), tuple((w.sid, w.due, g, h) for w, g, h in seen))
        if hot_key is not None and hot_key == self.hot_key:
            self.emit("hot_reuse", plan_id=self.plan_id, jobs=jobs, session_ids=sids,
                      priority=list(hot_key[1]), free=free)
            return
        self.hot_key = None
        p = await asyncio.to_thread(self.native or backend.choose, self.name, jobs, cap, self.delta)
        self.plan_id += 1
        self.emit("plan", plan_id=self.plan_id, policy=self.name, duration_us=clock() - start, jobs=jobs,
                  session_ids=sids, order=p.order, keep=p.keep, delay=p.delay, projection=projection, free=free,
                  planning_cap=cap, snapshot_us=now, planner="rust" if self.native else "python")
        allocation = retention(p, projection, seen, page)
        result = await self.e.control("residency_batch", plan_id=self.plan_id, allocation=allocation)
        if result["plan_id"] != self.plan_id:
            raise RuntimeError("Stale allocation reply")
        self.emit("allocation_reply", **result)
        self.e.starts = {w.sid: g + j[1] for (w, g, _), j in zip(seen, jobs)}
        try:
            await window.prefetch_one(self, p, projection, seen, jobs, now)
        finally:
            if self.name == "CacheWise":
                self.triple.inflight = None
        self.hot_key = hot_key


def monitored(row, opts, cfg, trial, client):
    folder = opts.output / row["run_id"]
    if any(json.loads(p.read_text())["status"] == "finished" for p in folder.glob("attempt-*/status.json")):
        print("Reused", row["run_id"], flush=True)
        return
    # Keep NVML polling out of WSL and of the inference event loop.
    with patch.object(runner.gpu_suite, "live", client.live):
        runner.measure(row, opts, cfg, trial)


def main():
    import resource
    from p3b_scale.demand import client, joint
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", nargs="+")
    parser.add_argument("--policies", nargs="+", default=["Ours", "MDD", "Native", "TripleKV", "CacheWise"])
    parser.add_argument("--pool-pages", type=int)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--rust", action="store_true", help="Use the native P1 planners before and after return")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    names = [backend.ALIASES.get(k, k) for k in args.policies]
    if (not set(names) <= set((*backend.PRIMARY, "CacheWise")) or len(set(names)) != len(names)
            or args.repeat < 1 or (args.pool_pages is not None and args.pool_pages < 64)):
        parser.error("Invalid policies, pool or repetition")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < 4096:
        resource.setrlimit(resource.RLIMIT_NOFILE, (4096, hard))
    if args.rust:
        from p3b_scale.demand import rust_runtime
        runtime, native = rust_runtime.build()
    else:
        runtime, native = joint.build(), None
    output = SCALE / "runs/rust" if args.rust else OUT
    print("Resident runtime", runtime, flush=True)
    os.environ.update(PYTHONPATH=str(runtime / "python") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                      PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="python", OMP_NUM_THREADS="2",
                      KV_P3B_L2_TRACE="0", KV_P3B_CHECK_ROWS="cpu")
    weights = None if args.dry_run else scale.model_hashes(scale.MODEL)
    for ref in args.design:
        design = extend.reference(ref)
        pack, cfg, n = design["pack"], design["config"], design["n"]
        if (lab.sha(scale.DATA) != design["input_sha256"] or lab.sha(SCALE / "inputs" / (pack + ".json.gz"))
                != design["bundle_sha256"] or (weights is not None and weights != design["model_sha256"])
                or design["calibration"] != lab.sha(SCALE / "calibration/short8.json")):
            raise ValueError("Source, calibration or model drift")
        if args.pool_pages is not None:
            cfg["capacity"]["scaled"] = args.pool_pages
            design["l1_tokens"] = (args.pool_pages // 2) * scale.PAGE
        mods = (runner, methods, backend, runner.warm, scale, runner.gpu_replay, runner.gpu_suite, active,
                window, extend, client)
        versions = {Path(m.__file__).name: lab.sha(Path(m.__file__)) for m in mods}
        versions["resident.py"] = lab.sha(Path(__file__))
        design.update(dispatch="demand-v4", source=json.loads((runtime / install.META).read_text()),
                      action_timeout_us=runner.DEMAND_TIMEOUT_US, fixed_host_pages=args.pool_pages, versions=versions,
                      repeat=args.repeat, reference=ref, read_window=window.LIMIT,
                      aiohttp_version=client.aiohttp.__version__, inference_limit=n + 8, control_limit=2*n + 8)
        key = lab.digest(design)[:12]
        storage = Path(design["storage_root"])
        opts = SimpleNamespace(model_path=scale.MODEL, output=output, storage_root=storage, frozen=SCALE / "inputs",
                               port=30741, context_length=design["context"], l1_tokens=design["l1_tokens"],
                               max_running=n, boot_timeout=360, request_timeout=240, batch=design["batch"],
                               cache_state=design["cache_state"], engine_args=design["engine_args"])
        if not args.dry_run and shutil.disk_usage(storage).free < design["pages"] * 1835008 + 2**30:
            raise OSError("Insufficient file pool")
        for name in names:
            sources = lab.sources(name)
            if name == "TripleKV-Oracle":
                sources["triple.py"] = lab.sha(SCALE / "triple.py")
            if name == "CacheWise":
                for path in (HERE / "extend.py", HERE / "cachewise.py", methods.ARCHIVE / "gpu_paper.py"):
                    sources[lab.relative(path)] = lab.sha(path)
            run = f"{pack.split('-')[1]}_{n}_{key}_{lab.digest(sources)[:12]}_{name}"
            row = dict(run_id=run, phase="scale", tier="scaled", pack=pack, policy=name, concurrency=n, restores=n,
                       planner_sha256=sources, demand_order="A" if name == "CacheWise" else name)
            print(run, flush=True)
            if args.dry_run:
                continue
            os.environ.update(KV_P3B_POLICY=row["demand_order"], KV_P3B_PAGE_US=str(cfg["page_us"]),
                              KV_P3B_USE_US=str(cfg["service_us_by_bucket"][0]))
            scale.freeze(output / run / "design.json", json.dumps(dict(design, row=row), indent=2).encode())
            trial = partial(scale.barrier_trial, controller=partial(Resident, native=native), readiness=runner.demand_ready)
            monitored(row, opts, cfg, trial, client)


if __name__ == "__main__":
    main()
