"""Dispatch-v1. Isolated GPU ablation with one common rebuild of the Ours kernel.

Only the derived, private B copy uses a different ordering of eligible offers.
The independently replayed order check uses the same physical eligibility,
read-protection rules and refusal receipts. No P3-v1 file or score is changed.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1] / "lab"
RUNS = LAB / "unified/runs/dispatch-v1"
sys.path.insert(0, str(LAB))
from p3_v1.baseline import Baseline  # noqa: E402
from p3_v1.runner import check_machine, require  # noqa: E402
from p3_v1.runtime import activate, sha, unpack  # noqa: E402


def independent(keys, pending, now, delta, mode):
    """Reconstruct the attempted order independently from the two-queue code."""
    if mode == "plan":
        return keys
    if mode == "base":
        return sorted(keys, key=lambda k: pending[k].due > now)
    if mode != "mdd":
        raise ValueError(mode)
    left = list(keys)
    result: list[str] = []
    while left:
        # Compare the full, two-job completion-order costs (past wait cancels).
        due = next((k for k in left if pending[k].due <= now), None)
        pre = next((k for k in left if pending[k].due > now), None)
        if pre is None or due is None:
            return result + left
        a = (pending[due].pages - pending[due].host) * delta
        b = (pending[pre].pages - pending[pre].host) * delta
        w = pending[pre].due - now
        first = a + max(0, a + b - w)
        second = max(0, b - w) + a + b
        picked = pre if second < first else due
        result.append(picked)
        left.remove(picked)
    return result


def derive(root, mode):
    """Add only two explicit hooks, in the verified temporary experiment tree."""
    import inspect

    require(mode in ("base", "mdd", "plan"), "unknown dispatch")
    target = root / "b/experiments/lab/unified"
    require(target.is_relative_to(root) and target.is_dir(), "missing isolated tree")
    sched = target / "executor/scheduler.py"
    checker = target / "audit/chain.py"
    rules = target / "executor/dispatch_rules.py"
    require(not rules.exists(), "already derived")
    rules.write_bytes((HERE / "dispatch_rules.py").read_bytes())
    main = sched.read_text(encoding="utf8")
    audit = checker.read_text(encoding="utf8")
    old_pick = "for k in self.eligible():"
    old_check = "skipped, ticket = eligible[:eligible.index(k)], dict(e)"
    require(
        main.count(old_pick) == audit.count(old_check) == 1, "dispatch seam changed"
    )
    new_pick = f"""for k in Dispatch({mode!r}).offers(
                self.eligible(), lambda key: self.rows[key].due <= self.now,
                lambda key: self.rows[key].due - self.now,
                lambda key: self.rows[key].pages - self.rows[key].host, self.page_us):"""
    main = "from .dispatch_rules import Dispatch\n" + main.replace(old_pick, new_pick)
    new_check = f"offered = independent(eligible, pending, now, state.page_us, {mode!r})\n                    skipped, ticket = offered[:offered.index(k)], dict(e)"
    audit = (
        audit.replace(old_check, new_check) + "\n\n" + inspect.getsource(independent)
    )
    for path, code in ((sched, main), (checker, audit)):
        compile(code, str(path), "exec")
        path.write_text(code, encoding="utf8", newline="\n")
    return {f.relative_to(target).as_posix(): sha(f) for f in (sched, checker, rules)}


def expected_kernel(base):
    return {
        **base.gpu["options"]["rust"],
        "binary": "bbc250e53708560129a5b0358e695069f3e5aeb99a52ee10b6f062d33ec27cb0",
    }


def protocol(base, mode, files):
    options = base.gpu["options"]
    return dict(
        backend="sglang",
        pack="test1",
        tier="tight",
        repeat=0,
        policy="Ours",
        reclaim="lru",
        respect_order=True,
        max_running=16,
        admission="ready",
        profile=options["profile"],
        rust=expected_kernel(base),
        engine=options["engine"],
        dispatch=mode,
        version="dispatch-v1",
        derived=files,
    )


def derived_files(base, mode):
    """Recreate the measured scheduler and its independent checker from the lock."""
    with TemporaryDirectory(prefix="kv-audit-") as tmp:
        root = Path(tmp)
        unpack(base, "b", root)
        return derive(root, mode)


def verify_identity(base, doc, data, derived):
    fp = data["fingerprint"]
    spec = fp["spec"]
    size, mode = spec["size"], spec["dispatch"]
    require(mode in derived and size in base.lock["sizes"], "wrong treatment")
    files = derived[mode]
    require(
        doc["release"] == base.lock["release"]["sha256"], "different frozen release"
    )
    require(
        spec == dict(protocol(base, mode, files), size=size) and doc["files"] == files,
        "different treatment or controls",
    )
    require(
        fp["input"] == doc["metrics"]["input"] == base.rows["b", size, "Ours"]["input"],
        "wrong input",
    )
    # Check all measured sources and the independent checker, not only the binary.
    sources = dict(base.gpu["sources"])
    prefix = "experiments/lab/unified/executor/"
    sources[prefix + "v1_rules.py"] = sources[prefix + "reclamation.py"]
    sources[prefix + "reclamation.py"] = sha(LAB / "p3_v1/binding.py")
    for name in ("dispatch_rules.py", "scheduler.py"):
        sources[prefix + name] = files["executor/" + name]
    require(fp["sources"] == sources, "different executor sources")
    require(
        doc["counts"]["actual"] == mode
        and doc["counts"]["n"] == size
        and doc["counts"]["stage"] == "b",
        "wrong dispatch counts",
    )
    return size, mode


def run(base, args, tmp):
    activate(base, "b", tmp)
    require(
        "unified.executor.scheduler" not in sys.modules
        and "unified.audit.chain" not in sys.modules,
        "expected a fresh interpreter",
    )
    files = derive(tmp, args.mode)
    from unified.protocols.trial import execute, engine, workload, write
    from unified.audit.metrics import audit
    from unified.policies import fast
    from unified.core.events import events
    from frozen_offers import inspect as verify_offers

    settings = dict(
        runtime=args.runtime.resolve(),
        model=args.model.resolve(),
        storage=args.storage.resolve(),
        port=31077,
    )
    sys.path.insert(0, str(settings["runtime"] / "python"))
    check_machine(base, "b", settings)
    kernel = tmp / "order.so"
    # Rust embeds source paths in diagnostic strings. Compile identical bytes
    # at the original absolute path and verify the complete binary as well.
    original = LAB / "unified/policies/order.rs"
    require(sha(original) == sha(fast.SOURCE), "different Rust source")
    fast.SOURCE = original
    stamp = fast.compile_kernel(kernel)
    print("Rust fingerprint", stamp, flush=True)
    # The current rebuild differs from the historical binary. All three arms,
    # including plan, use this version, with separate outputs from P3-v1.
    require(stamp == expected_kernel(base), "different dispatch-v1 kernel")
    common = protocol(base, args.mode, files)
    for size in args.sizes:
        spec = dict(common, size=size)
        require(
            engine.digest(workload(spec)) == base.rows["b", size, "Ours"]["input"],
            "changed workload",
        )
        if args.check:
            print(args.mode, size, files, flush=True)
            continue
        folder = execute((RUNS, spec, kernel, settings))
        report = audit(folder)
        metrics = dict(
            report["cohorts"]["all"],
            warm=report["warm"],
            outputs=report["outputs"],
            planning_ns=report["planning_ns"],
            decisions=report["parity"],
            input=engine.digest(workload(spec)),
        )
        base.compare("b", size, metrics)
        counts = verify_offers(
            events(folder / "events.jsonl.gz"), "b", size, actual=args.mode
        )
        require(counts["pages"] == metrics["read_pages"], "read count")
        record = dict(
            metrics=metrics,
            counts=counts,
            files=files,
            name=folder.relative_to(RUNS).as_posix(),
            finished=sha(folder / "finished.json"),
            release=base.lock["release"]["sha256"],
        )
        write(folder / "dispatch.json", record)
        print(args.mode, size, metrics["first_us"], folder, flush=True)


def summarize(base, sizes):
    rows = []
    derived = {m: derived_files(base, m) for m in ("base", "plan", "mdd")}
    environments = set()
    controls = {}
    for path in sorted(RUNS.glob("*/attempt-*/dispatch.json")):
        doc = json.loads(path.read_bytes())
        finished = path.parent / "finished.json"
        require(sha(finished) == doc["finished"], "changed trial")
        data = json.loads(finished.read_bytes())
        size, mode = verify_identity(base, doc, data, derived)
        if size not in sizes:
            continue
        require(
            doc["name"] == path.parent.relative_to(RUNS).as_posix(), "misplaced record"
        )
        environments.add(json.dumps(data["fingerprint"]["environment"], sort_keys=True))
        for key, val in data["files"].items():
            require(sha(path.parent / key) == val, "changed " + key)
        m = doc["metrics"]
        a = json.loads((path.parent / "audit.json").read_bytes())
        require(
            m
            == dict(
                a["cohorts"]["all"],
                warm=a["warm"],
                outputs=a["outputs"],
                planning_ns=a["planning_ns"],
                decisions=a["parity"],
                input=data["fingerprint"]["input"],
            ),
            "changed audit",
        )
        base.compare("b", size, m)
        require(
            m["n"] == 6 * size and m["read_pages"] == doc["counts"]["pages"],
            "bad dispatch summary",
        )
        replies = json.loads((path.parent / "requests.json").read_bytes())["replies"]
        require(
            len(replies) == size * 7
            and {r["rid"] for r in replies}
            == {f"chain-s{i}-{j}" for i in range(size) for j in range(7)},
            "wrong request set",
        )
        require(
            all(r["due"] <= r["sent"] <= r["first"] <= r["finished"] for r in replies),
            "invalid request timestamps",
        )
        first = [r["first"] - r["due"] for r in replies if not r["rid"].endswith("-0")]
        require(
            len(first) == m["n"] and min(first) >= 0 and sum(first) == m["first_us"],
            "wrong TTFT",
        )
        if mode == "plan":
            controls[size] = m["first_us"]
        rows.append(
            dict(
                mode=mode,
                n=size,
                recoveries=m["n"],
                first_us=m["first_us"],
                p99_us=sorted(first)[(99 * len(first) - 1) // 100],
                ready_us=m["ready_us"],
                admission_us=m["admission_us"],
                read_pages=m["read_pages"],
                reread_pages=m["reread_pages"],
                offers=doc["counts"]["offers"],
                issues=doc["counts"]["issues"],
                folder=doc["name"],
                events_sha256=data["files"]["events.jsonl.gz"],
                result_sha256=sha(path),
            )
        )
    require(
        len(environments) == 1
        and len(rows) == len(sizes) * 3
        and {(r["n"], r["mode"]) for r in rows}
        == {(n, m) for n in sizes for m in ("base", "plan", "mdd")},
        "incomplete comparison",
    )
    for row in rows:
        row["gain_plan_pct"] = round(
            100 * (1 - row["first_us"] / controls[row["n"]]), 4
        )
    rows.sort(key=lambda r: (r["n"], r["mode"]))
    with (HERE / "results/current_gpu.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("mdd", "base", "plan", "summary", "matrix"))
    cli.add_argument(
        "--sizes", nargs="+", type=int, choices=(64, 128, 256), default=[64, 128, 256]
    )
    for flag in ("model", "runtime", "storage"):
        cli.add_argument("--" + flag, type=Path, default=os.environ.get(flag.upper()))
    cli.add_argument("--check", action="store_true")
    options = cli.parse_args()
    if len(set(options.sizes)) != len(options.sizes):
        cli.error("duplicate size")
    frozen = Baseline()
    if options.mode == "summary":
        summarize(frozen, frozen.lock["sizes"])
    else:
        if not all((options.runtime, options.storage, options.model)):
            cli.error("expected the same model, runtime and storage as P3-v1")
        if options.mode == "matrix":
            # A separate interpreter per arm guarantees the archived modules
            # and SGLang server cannot reuse a different dispatch mode.
            for size in options.sizes:
                modes = (
                    ("plan", "mdd", "base") if size == 128 else ("base", "mdd", "plan")
                )
                for mode in modes:
                    cmd = [
                        sys.executable,
                        "-B",
                        __file__,
                        mode,
                        "--sizes",
                        str(size),
                        "--runtime",
                        str(options.runtime),
                        "--storage",
                        str(options.storage),
                        "--model",
                        str(options.model),
                    ]
                    if options.check:
                        cmd.append("--check")
                    subprocess.run(cmd, check=True)
            if not options.check and set(options.sizes) == set(frozen.lock["sizes"]):
                summarize(frozen, frozen.lock["sizes"])
        else:
            with TemporaryDirectory(prefix="kv-dispatch-") as scratch:
                run(frozen, options, Path(scratch))
