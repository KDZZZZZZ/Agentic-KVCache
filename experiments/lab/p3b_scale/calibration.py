"""Offline calibration for private short prefixes. No engine is started here."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import median
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = Path("/var/tmp/agentic-kv-p3b-runtime-762106e-rows-v2-reserve8")
RUNTIME = Path("/var/tmp/agentic-kv-p3b-runtime-762106e-cal-v3")
CONTROLLER = Path("python/sglang/srt/managers/cache_controller.py")
BASE_SHA = "0027e536277c57c175d70784e95eb45c751efe8d5fedc7107b5bf155b9980380"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare_runtime(base=BASE, target=RUNTIME):
    """Copy the pinned runtime once. The original engine and other runs are untouched."""
    require(sha(base / CONTROLLER) == BASE_SHA, "Unexpected HiCache control source")
    stamp = json.loads((base / "p3b-source.json").read_text())
    observer = CONTROLLER.parent.parent / "mem_cache/p3b_l2_observer.py"
    require(sha(base / observer) == stamp["host_observer_sha256"], "Unexpected L2 observer")
    text = (base / CONTROLLER).read_text()
    start = "                    hit_pages = self._page_transfer_kv_batch("
    end = "                        kv_derived_transfers,\n                    )\n                except Exception:"
    require(text.count(start) == text.count(end) == 1, "Cannot locate batch service boundaries")
    text = text.replace(start, "                    p3b_begin = time.monotonic_ns()\n" + start)
    text = text.replace(end, """                        kv_derived_transfers,
                    )
                    p3b_done = time.monotonic_ns()
                    from sglang.srt.mem_cache.experiment_io import event as p3b_log
                    p3b_log("p3b_page_batch", rid=operation.request_id, pages=len(batch_hashes),
                            completed=hit_pages, start_ns=p3b_begin, end_ns=p3b_done)
                except Exception:""")
    compile(text, str(CONTROLLER), "exec")
    stamp.update(batch_probe="native-host-v1", batch_base_sha256=BASE_SHA,
                 batch_controller_sha256=hashlib.sha256(text.encode()).hexdigest())
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent, prefix="p3b-cal-stage-") as tmp:
            staged = Path(tmp) / "runtime"
            shutil.copytree(base, staged, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
            (staged / CONTROLLER).write_bytes(text.encode())
            (staged / "p3b-source.json").write_text(json.dumps(stamp, indent=2) + "\n")
            staged.rename(target)
    require(json.loads((target / "p3b-source.json").read_text()) == stamp
            and sha(target / CONTROLLER) == stamp["batch_controller_sha256"]
            and sha(target / observer) == stamp["host_observer_sha256"], "Calibration runtime differs")
    print(target, stamp["batch_controller_sha256"])


def hold_samples(requests, native):
    """Supply the frozen warm-prefix lengths to the existing native L2 interval decoder."""
    sys.path.insert(0, str(HERE.parents[1]))
    from redesign.gpu.calibrate import host_use_intervals

    starts = [e["rid"] for e in native if e["event"] == "p3b_l2_at_first_token"]
    require(starts and len(starts) == len(set(starts)), "Missing or duplicate first-token telemetry")
    # Both prompts append 8 distinct tail tokens to the same private prefix.
    seeds = [dict(event="request", rid=None, sid=r["sid"], turn=0, input_tokens=r["input_tokens"])
             for r in requests]
    samples = host_use_intervals(seeds + requests, native)
    require(all(s["length_bucket"] == 0 for s in samples), "Unexpected long prompt")
    require(any(s["upper_us"] is not None for s in samples), "No complete native L2 observations")
    return samples


def summarize_hold(samples):
    """Bound the population median including missing and right-censored observations."""
    lower = median(s["lower_us"] for s in samples)
    upper = median(s["upper_us"] if s["upper_us"] is not None else math.inf for s in samples)
    return dict(count=len(samples), states=dict(sorted(Counter(s["state"] for s in samples).items())),
                median_lower_us=lower, median_upper_us=upper if math.isfinite(upper) else None)


def transfer_samples(native, anchor_us, batch):
    rows = []
    for e in native:
        if e["event"] != "p3b_page_batch" or e["start_ns"] < anchor_us * 1000:
            continue
        size, hits = e["pages"], e["completed"]
        ns = e["end_ns"] - e["start_ns"]
        require(0 <= hits <= size and size > 0 and ns > 0, "Invalid batch telemetry")
        rows.append(dict(rid=e["rid"], pages=size, completed=hits, start_ns=e["start_ns"],
                         end_ns=e["end_ns"], elapsed_us=ns / 1000, per_page_us=ns / 1000 / size,
                         included=hits == size == batch))
    anchors = [r["per_page_us"] for r in rows if r["included"]]
    require(anchors, "No fully delivered calibration batches of the requested size")
    return rows, max(1, round(median(anchors)))


def read_events(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def check_wave(folder, client):
    from p3b_scale import scale

    design = json.loads((folder.parent / "design.json").read_text())
    status = json.loads((folder / "status.json").read_text())
    row = design["row"]
    n = design["n"]
    require(status["status"] == "finished" and row == status["row"] and row["policy"] == "A"
            and design["dispatch"] == "calibration" and design["initial"] == "ready"
            and row["pack"] == design["pack"] and design["pack"].startswith(f"copilot-cal-{n}-")
            and design["source"]["batch_probe"] == "native-host-v1", "Not a completed native calibration")
    require(sha(scale.DATA) == design["input_sha256"], "Source drift")
    sets = json.loads(gzip.decompress(scale.DATA.read_bytes()))["sets"]
    bundle = HERE / "inputs" / (design["pack"] + ".json.gz")
    group = scale.build(sets["cal"], n)
    require(sha(bundle) == design["bundle_sha256"]
            and json.loads(gzip.decompress(bundle.read_bytes())) == group,
            "Calibration bundle differs")
    prior = {s["sid"]: s["turns"][1] for s in group}
    require(not any(r["session_id"] in prior for k, group in sets.items() if k != "cal" for r in group),
            "Test data in calibration")
    waits = [e for e in client if e["event"] == "tool_wait"]
    require(len(waits) == n and {w["sid"] for w in waits} == prior.keys(), "Missing initial wait")
    anchor, = {e["start_us"] for e in waits}
    requests = [e for e in client if e["event"] == "request"]
    require(len(requests) == n == len({r["rid"] for r in requests})
            and {r["sid"] for r in requests} == prior.keys()
            and not any(e["event"] in ("action_submit", "request_failure") for e in client),
            "Incomplete or non-native calibration")
    for r in requests:
        t = prior[r["sid"]]
        require(r["turn"] == 1 and r["output_tokens"] == t["output"] == 8
                and r["input_tokens"] == len(t["ids"]) == 64 * r["actual_lcp_pages"] + 8
                and r["due_us"] == anchor + t["gap_us"], "Prompt, generation or timing drift")
    pool, = [e["pool"] for e in client if e["event"] == "discovery"]
    prep, = [e for e in client if e["event"] == "cache_preparation"]
    require(prep["mode"] == "as_written" and prep["files"] == design["pages"]
            and prep["logical_bytes"] == prep["files"] * pool["page_bytes"] and prep["at_us"] <= anchor,
            "Incomplete warm state")
    return design, requests, anchor, pool


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def calibrate(folder, output):
    sys.path.insert(0, str(HERE.parent))
    client_path = folder / "client.jsonl"
    native_path = folder / "engine-io.jsonl"
    design, requests, anchor, pool = check_wave(folder, read_events(client_path))
    native = read_events(native_path)
    samples = hold_samples(requests, native)
    summary = summarize_hold(samples)
    batches, page_us = transfer_samples(native, anchor, design["batch"])
    require({r["rid"] for r in batches} <= {r["rid"] for r in requests}, "Unrelated batch in timed wave")
    output.parent.mkdir(parents=True, exist_ok=True)
    intervals_path, batches_path = output.with_suffix(".intervals.csv"), output.with_suffix(".batches.csv")
    write_table(intervals_path, samples)
    write_table(batches_path, batches)
    upper = summary["median_upper_us"]
    require(upper is not None, f"No finite upper endpoint for the host median: {summary}")
    profile = dict(calibration_run=design["row"]["run_id"], calibration_attempt=folder.name,
                   input_sha256=design["input_sha256"], bundle_sha256=design["bundle_sha256"],
                   source=design["source"], model_sha256=design["model_sha256"],
                   output_tokens=8, observed_page_bytes=pool["page_bytes"],
                   batch=design["batch"], page_us=page_us, service_us_by_bucket=[round(upper), None, None],
                   host_reclaim_intervals=summary,
                   use_model="Median upper endpoint from native first token to matched host prefix eligibility. "
                             "Incomplete or censored upper endpoints are unbounded. Only the short bucket was measured.",
                   timing_calibration="Median per-page service of successfully delivered full native KV batches. "
                                      "Includes host copy, excludes upstream queueing and client acknowledgements.",
                   batch_count=len(batches), full_batches=sum(r["included"] for r in batches),
                   partial_batches=sum(r["completed"] < r["pages"] for r in batches),
                   file_sha256={p.name: sha(p) for p in (client_path, native_path, folder / "status.json",
                                folder.parent / "design.json", intervals_path, batches_path, Path(__file__),
                                HERE.parents[1] / "redesign/gpu/calibrate.py",
                                HERE.parents[1] / "kv-replay/kv_experiments/gpu_calibrate.py")})
    output.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf8")
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-runtime", action="store_true")
    parser.add_argument("attempt", nargs="?", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "calibration/short8.json")
    args = parser.parse_args()
    if args.prepare_runtime:
        prepare_runtime()
    elif args.attempt:
        result = calibrate(args.attempt, args.output)
        print(args.output, result["page_us"], result["full_batches"], result["host_reclaim_intervals"])
    else:
        parser.error("Supply a completed attempt directory or --prepare-runtime")
