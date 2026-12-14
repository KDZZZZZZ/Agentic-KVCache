"""Immutable, resumable executions with source, input and hardware identities."""
import json
from pathlib import Path
from unified.policies.registry import policy
from unified.core.events import Recorder
from unified.backends.simulator import Simulator
from unified.executor.scheduler import Scheduler
from unified.executor.reclamation import protocol
from unified.executor.replay import replay
from .baseline import check_inputs, environment, source_hashes, engine
from .copilot import wave, requests
from .chain import chain


def workload(spec):
    group = (chain(spec["pack"], spec["size"], spec["tier"]) if "tier" in spec
             else wave(spec["pack"], spec["size"]))
    # Older calibration records predate the configurable admission controls.
    for name in ("max_running", "admission"):
        if name in spec:
            group[name] = spec[name]
    if profile := spec.get("profile"):
        group["page_us"] = profile["page_us"]
        for row in group["sessions"]:
            row["estimate"] = profile["hold_us"]
    return group


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def identify(group, spec):
    sources = source_hashes(spec["backend"] == "sglang")
    name = spec["policy"]
    if name.startswith(("snapshot:", "p1:")):
        sources.update(engine.sources(name, Path(name.split(":", 1)[1]).resolve()))
    return dict(spec=spec, sources=sources, input=engine.digest(group), environment=environment())


def execute(task):
    root, spec, kernel, settings = task
    check_inputs()
    group = workload(spec)
    identity = identify(group, spec)
    base = root / engine.digest(identity)
    base.mkdir(exist_ok=True, parents=True)
    if kernel and engine.sha(kernel) != spec["rust"]["binary"]:
        raise ValueError("changed Rust binary")
    for path in sorted(base.glob("attempt-*/finished.json")):
        old = json.loads(path.read_text())
        if (old["fingerprint"] == identity and all((path.parent / f).is_file()
                and engine.sha(path.parent / f) == sha for f, sha in old["files"].items())):
            return path.parent
    for i in range(1, 10000):
        dest = base / f"attempt-{i:04}"
        try:
            dest.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError("too many attempts")
    write(dest / "start.json", identity)
    try:
        files = ["events.jsonl.gz"]
        if spec["backend"] == "sglang":
            from unified.backends.sglang.client import physical
            physical(group, spec, kernel, settings, dest)
            files.extend(["requests.json", "command.json", "barrier.json", "drained.json", "server.log"])
        elif spec["backend"] == "cpu":
            rows = requests(group)
            b = Simulator(rows, group["host"], group["gpu"], group["page_us"], spec["release_us"])
            log = Recorder(dest / files[0])
            try:
                replay(Scheduler(rows, b, policy(spec["policy"], kernel), log, group["page_us"], group["batch"],
                                 protocol(spec["policy"], spec.get("reclaim", "plan"))))
            finally:
                log.close()
        else:
            raise ValueError(spec["backend"])
        if identify(group, spec) != identity:
            raise RuntimeError("source or environment changed during run")
        write(dest / "finished.json", dict(fingerprint=identity, files={f: engine.sha(dest / f) for f in files}))
        return dest
    except BaseException as exc:
        write(dest / "failed.json", dict(error=repr(exc)))
        raise
