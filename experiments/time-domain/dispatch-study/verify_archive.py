"""Reproduce the reviewed historical dispatch ZIP, isolated from the live lab.

Run with python -B verify_archive.py PATH_TO_ZIP. No compiler or GPU required.
The temporary worker uses the supplied worlds() and run() unchanged, serially.
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import random
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHA256 = "1a16d27b8bb03199f95de1b93bdec3b15ee63e8424785814f662e7b7834b275f"
ROOT = "kv_pair_potential/"
GROUPS = {"fresh": 48, "dev": 24, "archive": 63}
POLICIES = ("base", "plan", "mdd")
TIMINGS = {"wall_ms", "plan_cpu_ms"}
COUNTERS = (
    "dispatches",
    "ready_prefetch_conflict",
    "plan_inversion",
    "changed_vs_ready",
)

# Import via run_path because the supplied script registers a synthetic module
# named dispatch_contract. Its adapter changes cwd and replaces simulator.decide.
WORKER = """
import json, runpy
driver = runpy.run_path('kv_pair_potential/dispatch_contract.py')
for group in ('fresh', 'dev', 'archive'):
    rows = [r for w in driver['worlds'](group) for r in driver['run'](w)]
    print(json.dumps([group, rows], allow_nan=False), flush=True)
"""


def pair_bound(p, w, t):
    # An extra predecessor incurs its length minus the successor's unused slack.
    slack = [deadline - t - work for work, deadline in zip(p, w, strict=True)]
    return sum(max(0, -s) for s in slack) + sum(
        max(0, min(p[i] - max(0, slack[j]), p[j] - max(0, slack[i])))
        for i, j in itertools.combinations(range(len(p)), 2)
    )


def validate_pairs(reference):
    """Independent Python bound and exhaustive completion-order oracle."""
    rng = random.Random(2091213)
    exact = permutations = 0
    for k, expected in zip(range(1200), reference, strict=True):
        n = rng.randint(1, 7)
        p = [rng.randint(1, 20) for _ in range(n)]
        t = rng.randint(0, 10)
        ready = k % 2 == 0
        w = [rng.randint(-30, t if ready else 100) for _ in p]
        bound = pair_bound(p, w, t)

        def cost(order):
            work = itertools.accumulate(p[j] for j in order)
            return sum(
                max(0, t + end - w[i]) for i, end in zip(order, work, strict=True)
            )

        opt = min(map(cost, itertools.permutations(range(n))))
        row = [k, n, int(ready), bound, opt, math.factorial(n)]
        if (
            row != list(map(int, expected.values()))
            or bound > opt
            or (ready and bound != opt)
        ):
            raise ValueError(f"pair mismatch {row} vs {expected}")
        exact += bound == opt
        permutations += math.factorial(n)
    return dict(
        cases=1200, all_ready_by_design=600, exact=exact, permutations=permutations
    )


def compare(group, rows, reference):
    if len(rows) != GROUPS[group] * len(POLICIES):
        raise ValueError(f"unexpected row count for {group}")
    for index, (row, expected) in enumerate(zip(rows, reference, strict=True)):
        # The original DictWriter leaves absent Counter entries blank when
        # no eligible dispatch occurred. Check that exact representation first.
        actual = {k: str(v) for k, v in row.items() if k not in TIMINGS}
        for key in COUNTERS:
            actual.setdefault(key, "")
            row.setdefault(key, 0)
        frozen = {k: v for k, v in expected.items() if k not in TIMINGS}
        if actual != frozen or row["error"] or row["policy"] != POLICIES[index % 3]:
            raise ValueError(f"{group} row {index}: {actual} vs {frozen}")
        if (
            row["peak_pages"] > row["capacity"]
            or row["recoveries"] != row["concurrency"] * 6
        ):
            raise ValueError(f"invalid execution for {group} row {index}")
    for i, policy in enumerate(POLICIES):
        selected = rows[i::3]
        diffs = [
            base["J_us"] - current["J_us"]
            for base, current in zip(rows[::3], selected, strict=True)
        ]
        fields = (
            "J_us",
            "read_pages",
            "recoveries",
            *COUNTERS,
            "capacity_refusals",
            "p95_us",
            "max_us",
        )
        totals = {"sum_" + key: sum(r[key] for r in selected) for key in fields}
        yield dict(
            group=group,
            policy=policy,
            matched_rows=len(selected),
            fields_checked=len(frozen),
            wins=sum(x > 0 for x in diffs),
            ties=diffs.count(0),
            losses=sum(x < 0 for x in diffs),
            worst_extra_us=max(0, -min(diffs)),
            **totals,
        )


def verify(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unreviewed archive: refusing to execute")
    with zipfile.ZipFile(io.BytesIO(data)) as z, tempfile.TemporaryDirectory() as tmp:

        def reference(name):
            return csv.DictReader(
                io.StringIO(z.read(ROOT + name + ".csv").decode("utf8"), newline="")
            )

        for name in z.namelist():
            if (
                name.startswith("kv_executor_first_study/")
                or name == ROOT + "dispatch_contract.py"
            ):
                z.extract(name, tmp)
        summary = []
        command = [sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", WORKER]
        out = subprocess.check_output(command, cwd=tmp, text=True)
        for line in out.splitlines():
            group, rows = json.loads(line)
            summary.extend(compare(group, rows, reference("contract_" + group)))
            print(group, len(rows), "rows matched", flush=True)
        if [r["group"] for r in summary[::3]] != list(GROUPS):
            raise ValueError("incomplete archive replay")
        pairs = validate_pairs(reference("validation"))
        print(pairs)
        return summary, pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    results, validation = verify(parser.parse_args().archive)
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    for file, rows in [
        ("archive_verified.csv", results),
        ("pair_verified.csv", [validation]),
    ]:
        with (dest / file).open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
