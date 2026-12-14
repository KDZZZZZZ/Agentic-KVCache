"""Compare RF and RF-Cut plans on recorded A or B snapshots. No new measurement."""

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from audit_p3 import LAB, Baseline, activate, candidate, digest, read_result, sha  # noqa: E402


def original_waves(base, stage):
    ref = json.loads((HERE.parent / "results" / f"p3{stage}.json").read_bytes())
    _, source = candidate("Rank-Frontier")
    ident = dict(
        version="P3-v1",
        release=base.lock["release"]["sha256"],
        stage=stage,
        binding=sha(LAB / "p3_v1/binding.py"),
        **source,
    )
    if ref["release"] != ident["release"]:
        raise ValueError("release changed")
    for n in base.lock["sizes"]:
        entry = ref["results"][f"Rank-Frontier/{n}"]
        folder = LAB / "unified/runs/v1-candidates" / digest(ident) / str(n)
        if (
            digest(ident) != entry["folder"]
            or sha(folder / "result.json") != entry["sha256"]
        ):
            raise ValueError("baseline changed")
        metrics = read_result(
            folder, dict(ident, size=n, input=base.rows[stage, n, "Ours"]["input"])
        )
        base.compare(stage, n, metrics)
        yield n, folder, entry["sha256"], metrics


def scale_waves(base, stage, measured):
    from p3_v1.scale import INPUTS, frozen_reference, result_path, setup, validate

    for n in INPUTS:
        folder, checksum, row = frozen_reference(base, stage, n)
        if measured:
            key, _, _ = setup(base, stage, n, "RF-Cut")
            folder = result_path(key)
            observed = read_result(folder, key)
            validate(key, observed, row)
            checksum, row = sha(folder / "result.json"), observed
        yield n, folder, checksum, row


def verify(base, stage, *, scale=False, measured=False):
    import rank_first
    from unified.core.state import Snapshot
    from unified.core.events import events
    from unified.policies.lab import project
    from unified.policies.registry import policy

    other = "Rank-Frontier" if measured else "RF-Cut"
    target, alternative = candidate(other)
    method = policy(target)
    waves = scale_waves(base, stage, measured) if scale or measured else original_waves(base, stage)
    for n, folder, parent_sha, metrics in waves:
        evidence = json.loads((folder / "result.json").read_bytes())["evidence"]
        (log,) = (folder / f for f in evidence if Path(f).name == "events.jsonl.gz")
        count = maximum = 0
        for event in events(log):
            if event["kind"] != "decision":
                continue
            snapshot = Snapshot.decode(event["snapshot"])
            _, jobs, _ = project(snapshot)
            maximum = max(maximum, max((pages - hot for pages, hot, _, _ in jobs), default=0))
            if maximum > rank_first.BATCH or method.decide(snapshot).encode() != event["plan"]:
                raise ValueError(("different plan", stage, n, snapshot.version))
            count += 1
        if count != metrics["decisions"]:
            raise ValueError("incomplete audit")
        yield dict(
            stage=stage,
            n=n,
            decisions=count,
            max_miss=maximum,
            identical=count,
            parent_sha256=parent_sha,
            candidate_sha256=digest(alternative),
        )
    if candidate(other)[1] != alternative:
        raise ValueError("candidate changed during replay")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("a", "b"))
    extra = cli.add_mutually_exclusive_group()
    extra.add_argument("--scale", action="store_true", help="check RF-Cut on the 512 and 1024 RF waves")
    extra.add_argument("--measured", action="store_true", help="check RF on the independent RF-Cut waves")
    args = cli.parse_args()
    phase = args.stage
    base = Baseline()
    with TemporaryDirectory() as tmp:
        activate(base, phase, Path(tmp))
        result = list(verify(base, phase, scale=args.scale, measured=args.measured))
    folder = HERE / "results"
    folder.mkdir(exist_ok=True)
    suffix = "_measured" if args.measured else "_scale" if args.scale else ""
    with (folder / f"p3{phase}{suffix}_equivalence.csv").open(
        "w", encoding="utf8", newline=""
    ) as file:
        writer = csv.DictWriter(file, list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print(phase, sum(r["identical"] for r in result), "identical decisions")
