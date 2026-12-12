"""Run two-agent protocol checks and fresh-engine paired single-GPU replays under Linux."""
import argparse
import asyncio
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "kv-replay/kv_experiments"
sys.path.insert(0, str(ARCHIVE))
# The in-progress P3b matrix began before the return-order incumbent was added.
# Keep every resumed client on that exact prefix solver as well.
sys.path.insert(0, str(HERE.parents[1] / "frozen-v1"))
import prefix_solver
from gpu_replay import extent
from gpu_suite import attempt

POLICIES = ("A", "TripleKV-Oracle", "CacheWise", "RR-Evict", "MDD-Exact", "Ours")


def make_probe_bundle(directory):
    directory.mkdir(parents=True, exist_ok=True)
    sessions = []
    for i in range(2):
        ids = [205 + i] * 448
        turns = []
        for j in range(3):
            ids = [*ids, *([1010 + j] * 64)]
            turns.append({"ids": ids, "output": 4, "gap_us": 300000 if j else 0})
        sessions.append({"sid": f"p3b-probe-agent-{i}", "turns": turns})
    (directory / "debug.json.gz").write_bytes(gzip.compress(json.dumps(sessions).encode(), mtime=0))


def make_pair_bundle(directory):
    """Two calibration sessions whose initial prompts together exceed the small L1."""
    with gzip.open(ARCHIVE / "frozen/cal.json.gz","rt") as src:
        pack=json.load(src)
    sessions=[{**s,"turns":s["turns"][:3]} for s in (pack[3],pack[9])]
    directory.mkdir(parents=True, exist_ok=True)
    (directory/"two-agent-cal.json.gz").write_bytes(gzip.compress(json.dumps(sessions).encode(),mtime=0))


async def protocol_probe(engine):
    sid = "p3b-private-protocol"
    ids = [1000 + i % 17 for i in range(1024)]
    target = ids
    await engine.generate(sid, ids, 2)
    for n in range(5):
        gpu, host = await engine.coverage(sid, target)
        if extent(gpu) == 0 and extent(host) >= len(target):
            break
        await engine.generate(f"p3b-fill-{n}", [1200 + n] * 1856, 1)
        await asyncio.sleep(.1)
    gpu, host = await engine.coverage(sid, target)
    engine.emit("probe_resident", gpu=gpu, host=host)
    if extent(gpu) or extent(host) < len(target):
        raise RuntimeError("Protocol fixture did not produce a host-only prefix")
    common = {"claim_id": "p3b-probe-claim"}
    if not await engine.action("pin", sid, target, mode="acquire", revision=1, ttl_seconds=20, **common):
        raise RuntimeError("Native host PIN failed")
    blocked = await engine.action("demote", sid, target)
    _, protected = await engine.coverage(sid, target)
    if extent(protected) < len(target):
        raise RuntimeError("Pinned host prefix was reclaimed")
    if not await engine.action("pin", sid, target, mode="release", revision=2, **common):
        raise RuntimeError("Native host PIN release failed")
    if not await engine.action("demote", sid, target):
        raise RuntimeError("Native host-to-file DEMOTE failed")
    _, demoted = await engine.coverage(sid, target)
    if extent(demoted) >= len(target):
        raise RuntimeError("DEMOTE left the target fully host-resident")
    if not await engine.action("prefetch", sid, target):
        raise RuntimeError("Native file-to-host PREFETCH failed")
    _, restored = await engine.coverage(sid, target)
    if extent(restored) < len(target):
        raise RuntimeError("PREFETCH did not restore the prefix to DRAM")
    engine.emit("probe_verified", protected_demote_returned_completed=blocked,
                target_tokens=len(target), protected_tokens=extent(protected),
                after_demote_tokens=extent(demoted), after_prefetch_tokens=extent(restored))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["probe", "placement", "pair", "pilot", "formal"])
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--engine-source", required=True, type=Path,
                   help="directory created by prepare_runtime.py")
    p.add_argument("--output", type=Path, default=HERE / "runs")
    p.add_argument("--inputs", type=Path, default=HERE.parent / "data/gpu")
    p.add_argument("--storage-root", type=Path, default=Path("/mnt/e/tmp/agentic-kv-p3b-storage"))
    p.add_argument("--port", type=int, default=31479)
    p.add_argument("--config", type=Path, default=HERE / "config.json")
    p.add_argument("--only-policy", choices=POLICIES)
    p.add_argument("--only-pack", choices=["test1", "test2"])
    p.add_argument("--only-tier", choices=["loose", "tight"])
    args = p.parse_args()
    stored = json.loads((HERE.parent / "resource/results/run_manifest.json").read_text())
    if hashlib.sha256(Path(prefix_solver.__file__).read_bytes()).hexdigest() != stored["source_sha256"]["prefix_solver.py"]:
        raise RuntimeError("P3b requires the frozen P3a prefix solver")
    cfg = json.loads(args.config.read_text())
    source = args.engine_source.resolve()
    if not (source / "p3b-source.json").exists() or not (args.model / "model.safetensors").is_file():
        p.error("Provide the prepared engine source and a local model with complete weights")
    os.environ.update(PYTHONPATH=str(source / "python") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                      PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="python", OMP_NUM_THREADS="2",
                      KV_P3B_L2_TRACE="1" if args.phase=="pilot" else "0",
                      KV_P3B_CHECK_ROWS="device" if args.phase in ('pair','placement') else
                                         "cpu" if args.phase in ('pilot','formal') else "off")
    probe = args.phase == "probe"
    placement = args.phase == "placement"
    pair = args.phase == "pair"
    output = args.output.resolve()
    a = SimpleNamespace(
        model_path=args.model.resolve(),
        engine_args=["--attention-backend", cfg["attention_backend"], "--sampling-backend", "pytorch",
                     "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
                     "--mem-fraction-static", "0.64",
                     "--hicache-storage-prefetch-policy", "wait_complete",
                     "--chunked-prefill-size", "512", "--random-seed", "417"],
        output=output, storage_root=args.storage_root.resolve(), frozen=args.inputs.resolve(),
        context_length=2048 if probe or placement else 5504 if pair else cfg["context_length"], port=args.port,
        l1_tokens=4096 if probe or placement else 5632 if pair else cfg["l1_tokens"], max_running=2 if probe or pair or placement else 12,
        boot_timeout=420, request_timeout=600, batch=cfg["batch"], cache_state="cold_hint",
        protocol_probe=protocol_probe if probe else None)
    a.storage_root.mkdir(parents=True, exist_ok=True)
    if not probe:
        # DrvFs sequential reads avoid the per-page mmap faults of this shard.
        # The loader discards its temporary CPU copy before allocating HiCache.
        a.engine_args.append("--weight-loader-disable-mmap")
        if cfg.get("disable_overlap_schedule",False):
            a.engine_args.append("--disable-overlap-schedule")
    if probe or placement:
        a.frozen=output/"inputs"
        make_probe_bundle(a.frozen)
        rows=[dict(phase="debug",tier="debug",pack="debug",policy="Ours",concurrency=2,restores=4)]
        if placement:
            from placement_probe import run as competition_probe
            a.protocol_probe=competition_probe
            rows[0].update(phase="placement",tier="placement")
    elif pair:
        a.frozen=output/"inputs"
        make_pair_bundle(a.frozen)
        rows=[dict(phase="pair",tier="pair",pack="two-agent-cal",policy=pol,concurrency=2,restores=4)
              for pol in ("A","Ours")]
    elif args.phase=="pilot":
        rows=[dict(phase="pilot",tier="tight",pack="cal",policy=pol,concurrency=12,restores=72)
              for pol in ("A","Ours")]
    else:
        # The capability diagnostic has its own engine, pool and raw files.
        # A representability rejection is a recorded result of that diagnostic.
        diagnosis=subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"placement",
                        "--model",str(args.model),"--engine-source",str(source),"--port",str(a.port),
                        "--output",str(output),"--storage-root",str(a.storage_root),"--config",str(HERE/'config.json')],check=False)
        if diagnosis.returncode:
            prior=sorted((output/'placement_placement_debug_Ours').glob('attempt-*/status.json'))
            failure=json.loads(prior[-1].read_text()).get('error','') if prior else ''
            if 'competition fixture did not reach its target state' not in failure:
                raise RuntimeError('Native diagnostic failed; inspect the last placement attempt before formal runs')
        rows=[]
        rng=random.Random(cfg["matrix_seed"])
        for pack in ("test1","test2"):
            for tier in ("loose","tight"):
                policies=list(POLICIES)
                rng.shuffle(policies)
                rows.extend(dict(phase="formal",tier=tier,pack=pack,policy=pol,concurrency=12,restores=72)
                            for pol in policies)
    for row in rows:
        if any(key and row[field]!=key for key,field in ((args.only_pack,"pack"),
                (args.only_policy,"policy"),(args.only_tier,"tier"))):
            continue
        row["run_id"]="_".join([row["phase"],row["tier"],row["pack"],row["policy"]])
        with gzip.open(a.frozen/(row["pack"]+".json.gz"),"rt") as f:
            records=json.load(f)
        if len(records)<row["concurrency"]:
            raise RuntimeError(f"Insufficient independent sessions in {row['pack']}")
        for session in records[:row["concurrency"]]:
            if any(len(turn["ids"])+turn["output"]>a.context_length for turn in session["turns"]):
                raise ValueError(f"Context limit would truncate session {session['sid']}")
        row["restores"]=sum(len(s["turns"])-1 for s in records[:row["concurrency"]])
        run=output/row["run_id"]
        design=dict(row=row,model=str(args.model.resolve()),port=a.port,l1_tokens=a.l1_tokens,
                    max_running=a.max_running,context_length=a.context_length,engine_args=a.engine_args,
                    planner_inputs=cfg,source=json.loads((source/"p3b-source.json").read_text()),
                    row_validation=os.environ['KV_P3B_CHECK_ROWS'],observe_l2=os.environ['KV_P3B_L2_TRACE'],
                    bundle_sha256=hashlib.sha256((a.frozen/(row["pack"]+".json.gz")).read_bytes()).hexdigest())
        if placement:
            fixture = HERE / "placement_probe.py"
            design["placement_sha256"] = hashlib.sha256(fixture.read_bytes()).hexdigest()
        run.mkdir(exist_ok=True,parents=True)
        manifest=run/"design.json"
        if manifest.exists() and json.loads(manifest.read_text())!=design:
            for previous in run.glob("attempt-*"):
                result=previous/"status.json"
                if result.exists() and json.loads(result.read_text()).get("status") in ("starting","finished"):
                    raise ValueError(f"Changed configuration for a live or finished trial: {row['run_id']}")
                if not (previous/"design.json").exists():
                    (previous/"design.json").write_bytes(manifest.read_bytes())
            manifest.write_text(json.dumps(design,indent=2)+"\n")
        elif not manifest.exists():
            manifest.write_text(json.dumps(design,indent=2)+"\n")
        attempt(row,a,cfg)
        if not any(json.loads(s.read_text()).get("status")=="finished" for s in run.glob("attempt-*/status.json")):
            raise SystemExit(f"Trial did not complete: {run}")


if __name__=="__main__":
    main()
