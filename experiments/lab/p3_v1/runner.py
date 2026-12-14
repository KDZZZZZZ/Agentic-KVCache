"""One candidate at a time, using the original per-wave P3 entry points."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile

from .baseline import HERE
from .runtime import activate, candidate, execution_name, sha


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_result(folder, identity):
    result = folder / "result.json"
    if not result.exists():
        require(not (folder / "events.jsonl.gz").exists() and
                not any(folder.glob("*/attempt-*/finished.json")),
                "raw evidence already exists without a verified score; inspect it before measuring again")
        return None
    record = json.loads(result.read_bytes())
    require(record.pop("checksum") == digest(record) and record["identity"] == identity,
            "candidate record changed; refusing automatic rerun")
    require(record["evidence"], "missing candidate evidence")
    for name, expected in record["evidence"].items():
        path = (folder / name).resolve()
        require(path.is_relative_to(folder.resolve()) and path.is_file() and sha(path) == expected,
                f"candidate evidence changed: {name}")
    return record["metrics"]


def save_result(folder, identity, row, evidence):
    data = dict(identity=identity, metrics=row, evidence=evidence)
    data["checksum"] = digest(data)
    from unified.protocols.trial import write
    write(folder / "result.json", data)


def check_machine(base, stage, settings):
    from unified.protocols.baseline import environment
    require(environment() == (base.host if stage == "a" else base.gpu)["environment"],
            "different CPU, platform or Python environment")
    require(settings["storage"] and str(settings["storage"]) == base.gpu["options"]["engine"]["storage"],
            "different storage path")
    if stage == "a":
        import torch
        import sglang
        from unified.backends.sglang.prepare import verify
        require(str(torch.__version__) == base.host["torch"] and
                verify(Path(sglang.__file__).resolve().parents[2]) == base.host["runtime"],
                "different host runtime")
    else:
        from unified.backends.sglang.client import preflight
        require(settings["runtime"] and settings["model"], "set RUNTIME and MODEL or supply their paths")
        require(preflight(settings) == base.gpu["options"]["engine"],
                "different GPU, driver, model, storage, runtime or packages")


def measure(stage, folder, spec, group, settings, kernel=None):
    if stage == "a":
        from unified.backends.sglang.host_check import check
        log = folder / "pending.jsonl.gz"
        group = dict(group, hold_us=spec["profile"]["hold_us"])
        with tempfile.TemporaryDirectory(dir=settings["storage"]) as storage:
            row = check(group, spec["policy"], storage, log, kernel)
        require(row["available_pages"] == group["host"], "host slots not returned")
        row["log"] = "events.jsonl.gz"
        log.rename(folder / row["log"])
        return row, {row["log"]: row["sha256"]}

    from unified.protocols.trial import execute
    return score_gpu(folder, execute((folder, spec, kernel, settings)))


def score_gpu(folder, path):
    from unified.audit.metrics import audit
    report = audit(path)
    row = dict(report["cohorts"]["all"], warm=report["warm"], outputs=report["outputs"],
               planning_ns=report["planning_ns"], decisions=report["parity"])
    evidence = {p.relative_to(folder).as_posix(): sha(p) for p in path.iterdir() if p.is_file()}
    return row, evidence


def execute_candidate(base, args, stage, cache):
    with tempfile.TemporaryDirectory(prefix="p3-v1-") as tmp:
        activate(base, stage, Path(tmp))
        from unified.protocols.trial import workload, engine
        from unified.executor.reclamation import protocol
        name, source = candidate(args.policy)
        require(source["plugin"] not in base.lock["policies"], "reserved control name")
        rule = protocol(name, "lru")
        identity = dict(version="P3-v1", release=base.lock["release"]["sha256"], stage=stage,
                        binding=sha(HERE / "binding.py"), **source)
        directory = cache / digest(identity)
        settings: dict | None = None
        comparisons: list[dict] = []
        for size in args.sizes:
            spec = dict(backend="sglang", pack="test1", tier="tight", repeat=0, size=size,
                        policy=name, reclaim="lru", respect_order=rule.respect_order,
                        max_running=16, admission="ready", profile=base.gpu["options"]["profile"])
            group = workload(spec)
            key = dict(identity, size=size, input=engine.digest(group))
            require(key["input"] == base.rows[stage, size, "Ours"]["input"], "input drift")
            dest = directory / str(size)
            row = read_result(dest, key)
            print(stage, size, source["plugin"], "cached" if row else "missing",
                  "reclaim=" + rule.mode, "predecessors=" + str(rule.respect_order), flush=True)
            if args.command == "plan":
                continue
            if row is None:
                if args.command != "run":
                    raise FileNotFoundError(f"no recorded candidate at {dest}")
                if settings is None:
                    settings = {k: Path(v).resolve() if (v := getattr(args, k)) else None
                                for k in ("storage", "runtime", "model")}
                    settings["port"] = 31077
                    check_machine(base, stage, settings)
                    settings["storage"].mkdir(parents=True, exist_ok=True)
                if stage == "b":
                    spec["engine"] = base.gpu["options"]["engine"]
                dest.mkdir(parents=True, exist_ok=True)
                # Exclusive ownership prevents two invocations measuring one key.
                marker = dest / "running"
                marker.touch(exist_ok=False)
                try:
                    require(not (dest / "result.json").exists(), "candidate already completed")
                    require(candidate(name)[1] == source, "plugin changed before execution")
                    spec["policy"] = execution_name(name, source)
                    row, evidence = measure(stage, dest, spec, group, settings)
                    require(candidate(name)[1] == source, "plugin changed during execution")
                    row["input"] = key["input"]
                    base.compare(stage, size, row)
                    save_result(dest, key, row, evidence)
                finally:
                    marker.unlink()
            comparisons.extend(dict(candidate=source["plugin"], **r) for r in base.compare(stage, size, row))
        if comparisons:
            write_comparisons(directory, comparisons)


def write_comparisons(directory, rows):
    sizes = "-".join(str(n) for n in sorted({r["size"] for r in rows}))
    path = directory / f"comparison-{sizes}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path)
