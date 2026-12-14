"""Join Windows nvidia-smi samples to the server-log time span of audited generations."""
import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path
import re
from statistics import median

STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^]]*\].*?ReqTimeStats\(rid=([^,]+),.*?entry_time=([\d.]+)")
FIELDS = ("clock_mhz", "utilization_pct", "power_w", "temperature_c", "memory_mib")


def measure(path, events, readings):
    stamps = {}
    with path.open(encoding="utf8", errors="replace") as f:
        for line in f:
            hit = STAMP.search(line)
            if hit:
                finish = datetime.fromisoformat(hit[1]) + timedelta(seconds=1)
                enter = datetime.fromtimestamp(float(hit[3]))
                if not 0 < (finish - enter).total_seconds() < 241:
                    raise ValueError("Check host and server clock zones")
                stamps[hit[2]] = enter, finish
    for key in ("warm_rid", "rid"):
        times = [stamps[r[key]] for r in events]
        start, end = min(t[0] for t in times), max(t[1] for t in times)
        samples = [row for t, row in readings if start <= t < end]
        if not samples:
            raise ValueError(f"Missing telemetry for {path} {key}")
        event = events[0]
        output = dict(run_id=event["run_id"], policy=event["policy"], phase="warm" if key == "warm_rid" else "timed",
                      start=start, end_exclusive=end, samples=len(samples))
        for name, values in zip(FIELDS, zip(*samples), strict=True):
            output.update({name + "_min": min(values), name + "_median": median(values), name + "_max": max(values)})
        yield output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True, action="append")
    args = parser.parse_args()
    data: list[tuple[datetime, list[float]]] = []
    for log in args.log:
        with log.open(encoding="utf8") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            if len(header) != 6 or not header[1].strip().startswith("clocks.current.sm"):
                raise ValueError("Unexpected nvidia-smi columns")
            data.extend((datetime.strptime(t, "%Y/%m/%d %H:%M:%S.%f"), list(map(float, values)))
                        for t, *values in reader if len(values) == len(FIELDS))
    if any(a[0] >= b[0] for a, b in zip(data, data[1:])):
        raise ValueError("Overlapping or unordered GPU telemetry")
    with (args.tables / "demand_events.csv").open(encoding="utf8") as stream:
        sessions = list(csv.DictReader(stream))
    rows = []
    with (args.tables / "demand_attempts.csv").open(encoding="utf8") as stream:
        for run in csv.DictReader(stream):
            if run["status"] == "finished":
                events = [e for e in sessions if e["run_id"] == run["run"]]
                path = args.runs / run["run"] / run["attempt"] / "server.log"
                rows.extend(measure(path, events, data))
    with (args.tables / "demand_gpu.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
