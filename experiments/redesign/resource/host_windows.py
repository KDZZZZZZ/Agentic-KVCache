"""Compare logical P3a reads with the Windows whole-disk byte counter."""
import argparse
from bisect import bisect_left, bisect_right
import csv
import json
from pathlib import Path


def summarize(folder):
    logs = []
    for path in sorted(folder.glob("host_disk_*.csv")):
        with path.open(encoding="utf-8-sig") as f:
            samples = list(csv.DictReader(f))
        times = [int(s["unix_ms"]) for s in samples]
        if not times or times != sorted(times):
            raise ValueError(f"Invalid timestamps in {path}")
        logs.append((path.name, times, samples))
    records = []
    for line in (folder / "runs.jsonl").read_text().splitlines():
        run = json.loads(line)
        # Enclose the complete run including idle time, plus one second on
        # either side for counter sampling latency. Other processes are included.
        start = run["start_ns"] // 1_000_000 - 1000
        end = run["end_ns"] // 1_000_000 + 1001
        log, = [x for x in logs if x[1][0] <= start and end <= x[1][-1]]
        name, times, samples = log
        lo, hi = bisect_right(times, start)-1, bisect_left(times, end)
        gaps = [times[i+1] - times[i] for i in range(lo, hi)]
        data = dict(pack=run["pack"], repeat=run["repeat"], order=run["order"], policy=run["policy"],
                    log=name, start_ms=times[lo], end_ms=times[hi], max_gap_ms=max(gaps),
                    logical_bytes=run["logical_read_bytes"], guest_bytes=run["process_read_bytes"])
        for key in ("read_bytes", "write_bytes"):
            values = [int(s[key]) for s in samples[lo:hi+1]]
            if values != sorted(values):
                raise ValueError(f"Disk counter reset in {name}")
            data["disk_" + key] = values[-1] - values[0]
        data["disk_to_logical"] = data["disk_read_bytes"] / data["logical_bytes"]
        records.append(data)
    with (folder / "host_windows.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=records[0])
        out.writeheader()
        out.writerows(records)
    print(len(records), "runs. Max sample gap (ms)", max(r["max_gap_ms"] for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent / "results/diagnostic")
    summarize(parser.parse_args().dir)
