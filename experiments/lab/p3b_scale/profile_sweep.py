"""Change one calibrated input at a time on the same measured initial residency."""
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from p3b_scale import report, runner, snapshot_check  # noqa: E402


def sweep():
    profile = HERE / "calibration/short8.json"
    short = runner.parameters(profile)
    with (HERE / "initial_replay.csv").open(encoding="utf8") as f:
        prior = {(int(r["n"]), r["policy"]): r for r in csv.DictReader(f)}
    data = []
    for n in (64, 128):
        (initial, capacity, delta, batch), _ = snapshot_check.opening(HERE / "runs", n, "Ours")
        for page, hold in ((False, False), (True, False), (False, True), (True, True)):
            inputs = [(sid, a, b, w, short["service_us_by_bucket"][0] if hold else u)
                      for sid, a, b, w, u in initial]
            duration = short["page_us"] if page else delta
            for row in snapshot_check.replay(n, inputs, capacity, duration, batch):
                if not page and not hold:
                    report.verify({k: str(v) for k, v in row.items()} == prior[n, row["policy"]], "Legacy replay drift")
                data.append(dict(short_page=page, short_hold=hold, **row))
        for path in (HERE / "runs/active").glob(f"test1_{n}_*/attempt-*/status.json"):
            design = json.loads((path.parents[1] / "design.json").read_text())
            if (design["dispatch"] != "batch-v3" or design["row"]["policy"] == "A"
                    or design["calibration"] != report.lab.sha(profile)
                    or json.loads(path.read_text())["status"] != "finished"):
                continue
            events = list(report.rows(path.with_name("client.jsonl")))
            plan = next(e for e in events if e["event"] == "plan")
            due = {e["sid"]: e["due_us"] - e["start_us"] for e in events if e["event"] == "tool_wait"}
            actual = [(sid, a, b, due[sid], u) for sid, (a, b, _, u)
                      in zip(plan["session_ids"], plan["jobs"], strict=True)]
            report.verify(actual == inputs and duration == design["config"]["page_us"]
                          and batch == design["batch"], "New and old snapshots differ")
    return data


if __name__ == "__main__":
    results = sweep()
    report.output("profile_sweep.csv", results)
    print("profile_sweep", len(results))
