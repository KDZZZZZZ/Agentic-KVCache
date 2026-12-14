"""Check the multi-batch boundary on HIGH.md's original Copilot cal cases."""

import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "online-feedback"))
sys.path.insert(0, str(HERE.parent / "order-search"))

import high_replay as high  # noqa: E402
import kv_order_search  # noqa: E402
import rank_first  # noqa: E402


def rows():
    high.q.selection.verify_lock()
    high.high_order.kernel()
    kv_order_search._kernel()
    cal, d = high.q.selection.calibration("copilot")
    names = ("Rank-Reserve", "Rank-Now", "Rank-Frontier", "Dynasearch-1T")
    plugins = high.planners(names)
    for n in (128, 256):
        for scale in (0.5, 0.75):
            cap = round(high.e.cpu.calibrated_capacity(cal, n) * scale)
            base = high.OUT / "high" / f"native_{n}_{scale}_Ours.csv"
            with base.open(encoding="utf8", newline="") as stream:
                (ref,) = csv.DictReader(stream)
            if (int(ref["capacity"]), int(ref["delta"])) != (cap, d):
                raise ValueError("different control")
            for name in ("Ours", *names):
                eligible = reads = 0
                plugin = high.original if name == "Ours" else plugins[name]

                def decide(jobs, m, step):
                    nonlocal eligible, reads
                    if rank_first.atomic(jobs, m, step) is not None:
                        eligible += 1
                        reads += any(size > r for size, r, _, _ in jobs)
                    return plugin(jobs, m, step)

                r = high.measure(
                    name, decide, high.observed_simulator(), cal[:n], cap, d, True
                )
                if name == "Ours" and (
                    r["plan_digest"] != ref["plan_digest"]
                    or r["J_us"] != int(ref["J_us"])
                ):
                    raise ValueError("different Ours trajectory")
                yield dict(
                    n=n,
                    cap_x=scale,
                    method=name,
                    J_us=r["J_us"],
                    p99_us=r["p99_us"],
                    read_pages=r["read_pages"],
                    replans=r["replans"],
                    plans_with_misses=r["with_read"],
                    eligible=eligible,
                    eligible_with_misses=reads,
                    plan_digest=r["plan_digest"],
                )


if __name__ == "__main__":
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    high.q.bench.write_csv(dest / "large_pages.csv", list(rows()))
