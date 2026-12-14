"""Add CacheWise to an immutable demand wave without invalidating other arms.

Use a separate interpreter per design so the two archived versions of the
GPU client can never share imported modules. Only project sources and the
checked-in, hash-verified restoration patches are loaded.
"""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SCALE = HERE.parent
RUNS = SCALE / "runs/demand"
sys.path.insert(0, str(SCALE.parent))
import methods  # noqa: E402
import engine as lab  # noqa: E402
from p3b_scale import scale  # noqa: E402
from p3b_scale.demand import install  # noqa: E402


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def reference(key):
    check(re.fullmatch("[0-9a-f]{12}", key), "Invalid design fingerprint")
    path, = RUNS.glob(f"*_{key}_*_Ours/design.json")
    design = json.loads(path.read_text())
    row = design.pop("row")
    check(lab.digest(design)[:12] == key and row["policy"] == "Ours" and
          design["dispatch"] in ("demand-v1", "demand-v2"), "Unknown design")
    check(design["action_timeout_us"] == 120_000_000 if design["dispatch"] == "demand-v2"
          else "action_timeout_us" not in design, "Unknown action deadline")
    check(Path(design["model"]) == scale.MODEL and
          design["storage_root"] == "/mnt/e/tmp/agentic-kv-p3b-scale-storage", "Unexpected local paths")
    check(re.fullmatch("copilot-test[123]-[0-9]+-[0-9a-f]{12}", design["pack"]), "Unexpected bundle")
    return design


def restore_clients(folder, design):
    for path, patch in [(SCALE / "runner.py", "reproduce_demand_v1.patch"),
                        (methods.ARCHIVE / "gpu_replay.py", "reproduce_gpu_v1.patch")]:
        target = folder / path.name
        shutil.copyfile(path, target)
        if design["dispatch"] == "demand-v1":
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", str(HERE / patch)], cwd=folder, check=True)
        check(lab.sha(target) == design["versions"][path.name], f"Frozen client mismatch: {path.name}")


def extend(key, dry_run):
    design = reference(key)
    with TemporaryDirectory(prefix="p3b-frozen-") as directory:
        folder = Path(directory)
        restore_clients(folder, design)
        sys.path.insert(0, str(folder))
        import runner
        from p3b_scale import active
        from p3b_scale.demand.cachewise import CacheWiseController

        mods = (runner, methods, runner.backend, runner.warm, scale, runner.gpu_replay, runner.gpu_suite, active)
        versions = {Path(m.__file__).name: lab.sha(Path(m.__file__)) for m in mods}
        check(versions == design["versions"], "Shared code drift")
        source = install.build()
        check(json.loads((source / install.META).read_text()) == design["source"], "Engine drift")
        n, pack, cfg = design["n"], design["pack"], design["config"]
        storage = Path(design["storage_root"])
        frozen = SCALE / "inputs"
        check(lab.sha(scale.DATA) == design["input_sha256"] and
              lab.sha(frozen / (pack + ".json.gz")) == design["bundle_sha256"] and
              lab.sha(SCALE / "calibration/short8.json") == design["calibration"], "Input or calibration drift")
        if not dry_run:
            check(scale.model_hashes(scale.MODEL) == design["model_sha256"], "Model drift")
            check(shutil.disk_usage(storage).free >= design["pages"] * 1835008 + 2**30, "Insufficient file pool")
        sources = lab.sources("CacheWise")
        for path in (Path(__file__), HERE / "cachewise.py", methods.ARCHIVE / "gpu_paper.py"):
            sources[lab.relative(path)] = lab.sha(path)
        name = f"{pack.split('-')[1]}_{n}_{key}_{lab.digest(sources)[:12]}_CacheWise"
        # Only the in-engine demand ordering is shared with Native. The timed
        # pre-return controller, state and policy hashes are CacheWise's own.
        row = dict(run_id=name, phase="scale", tier="scaled", pack=pack, policy="CacheWise",
                   concurrency=n, restores=n, planner_sha256=sources, demand_order="A")
        print(name, design["dispatch"], "pages", design["pages"], flush=True)
        if dry_run:
            return
        os.environ.update(PYTHONPATH=str(source / "python") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                          PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="python", OMP_NUM_THREADS="2",
                          KV_P3B_L2_TRACE="0", KV_P3B_CHECK_ROWS="cpu", KV_P3B_POLICY=row["demand_order"],
                          KV_P3B_PAGE_US=str(cfg["page_us"]), KV_P3B_USE_US=str(cfg["service_us_by_bucket"][0]))
        opts = SimpleNamespace(model_path=scale.MODEL, output=RUNS, storage_root=storage, frozen=frozen, port=30741,
                               context_length=design["context"], l1_tokens=design["l1_tokens"], max_running=n,
                               boot_timeout=360, request_timeout=240, batch=design["batch"],
                               cache_state=design["cache_state"], engine_args=design["engine_args"])
        ready = active.ready if design["dispatch"] == "demand-v1" else runner.demand_ready
        trial = partial(scale.barrier_trial, controller=CacheWiseController, readiness=ready)
        scale.freeze(RUNS / name / "design.json", json.dumps(dict(design, row=row), indent=2).encode())
        runner.measure(row, opts, cfg, trial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(args.design) == 1:
        extend(args.design[0], args.dry_run)
    else:
        for key in args.design:
            subprocess.run([sys.executable, "-B", __file__, key] + (["--dry-run"] if args.dry_run else []), check=True)
