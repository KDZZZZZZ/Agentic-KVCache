"""Counterbalance the two policies on the original P3a files and record clock windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

from replay import (HERE, REDESIGN, RealDriver, Turn, backing_files, proc_reads,
                    simulate, torch, warm, write_json)


def run(scratch, output):
    source = HERE / "results"
    workload = REDESIGN / "data/lmcache.json.gz"
    manifest = json.loads((source / "run_manifest.json").read_text())
    cal = json.loads((source / "calibration.json").read_text())
    raw = [json.loads(line) for line in (source / "runs.jsonl").read_text().splitlines()]
    reference = {(r["pack"], r["policy"]): r for r in raw if r["tier"] == "tight"}
    if sha256(workload.read_bytes()).hexdigest() != manifest["workload_sha256"]:
        raise ValueError("Workload changed since P3a")
    with gzip.open(workload, "rt") as f:
        data = json.load(f)
    scratch.mkdir(parents=True, exist_ok=True)
    mount = subprocess.check_output(["findmnt", "-T", str(scratch), "-n", "-o", "SOURCE,FSTYPE,TARGET"],
                                    text=True).strip()
    if scratch.resolve() != Path(cal["scratch"]).resolve() or mount != cal.get("mount", mount):
        raise ValueError("Use the original calibrated mount for this comparison")
    order = ["AB", "BA", "BA", "AB"]
    design = dict(original=manifest["config_hash"], seed_order=order, A="A", B="Ours",
                  reverse_for_test2=True, scratch=str(scratch), mount=mount, torch=torch.__version__,
                  driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  clock="Unix nanoseconds. UTC offset sampled just after the timed run.")
    key = sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()
    db = output / "runs.jsonl"
    old = [json.loads(s) for s in db.read_text().splitlines()] if db.exists() else []
    if any(r["config_hash"] != key for r in old):
        raise ValueError("Use a new output directory for a different experiment")
    done = {(r["pack"], r["repeat"], r["policy"]) for r in old}
    write_json(output / "manifest.json", dict(design, config_hash=key))
    torch.set_num_threads(1)
    for pack in ("test1", "test2"):
        ref = reference[pack, "A"]
        n, j, cap, rate = (ref[k] for k in ("agents", "transition_index", "capacity", "page_us"))
        sessions = data["sets"][pack][:n]
        ids = [s["session_id"] for s in sessions]
        if ids != ref["session_ids"] or rate != cal["baseline_page_us"]:
            raise ValueError("P3a snapshot or planning rate differs")
        turns = [s["records"][j] for s in sessions]
        sizes = [t["n_pages"] for t in turns]
        traces = [[Turn(t["n_pages"], t["gap_us"], t["u_hat_us"], t["use_us"])] for t in turns]
        common = dict(batch=cal["anchor_batch"], mode="soft", initial=warm(sizes, cap),
                      actions=True, profile="paired")
        for policy in ("A", "Ours"):
            r = reference[pack, policy]
            prediction = simulate(traces, cap, rate, policy, **common)
            if (r["session_ids"] != ids or r["config_hash"] != design["original"]
                    or any(r["des_" + k] != prediction[k] for k in ("J_us", "read_pages", "p95_us"))):
                raise ValueError("Original DES prediction did not reproduce")
        pending = []
        for rep, letters in enumerate(order):
            sequence = letters if pack == "test1" else letters[::-1]
            pair = [(pack, rep, design[k]) for k in sequence]
            if any(x in done for x in pair):
                if not all(x in done for x in pair):
                    raise ValueError("Interrupted pair. Retain the partial log and use a fresh --out")
                continue
            pending.append((rep, sequence))
        if not pending:
            continue
        print(pack, "preparing", sum(sizes), "pages", flush=True)
        with backing_files(scratch, sizes, cal["page_bytes"], cal["model"]) as store:
            for rep, sequence in pending:
                for pos, label in enumerate(sequence):
                    policy = design[label]
                    ref = reference[pack, policy]
                    before = time.time_ns()
                    with ThreadPoolExecutor(max_workers=1) as lane:
                        driver = RealDriver(*store, sizes, cap, lane, page_bytes=cal["page_bytes"],
                                            measure_delivery=True)
                        obs = simulate(traces, cap, rate, policy, driver=driver, **common)
                        end = time.time_ns()
                        origin = end - (time.monotonic_ns() - driver.origin)
                        reads = proc_reads()
                        if driver.reads != obs["read_pages"] or any(driver.bufs) or obs["recoveries"] != n:
                            raise RuntimeError("Read accounting or completion mismatch")
                        row = dict(pack=pack, tier="tight", capacity=cap, policy=policy, repeat=rep,
                                   position=pos, order=sequence, config_hash=key, agents=n,
                                   transition_index=j, session_ids=ids, page_us=rate, status="complete",
                                   setup_start_ns=before, start_ns=origin, end_ns=end, **obs,
                                   des_J_us=ref["des_J_us"], des_p95_us=ref["des_p95_us"],
                                   des_read_pages=ref["des_read_pages"], delivery_batches=driver.delivery,
                                   logical_read_bytes=driver.reads * cal["page_bytes"],
                                   process_read_bytes=reads - driver.bytes0 if None not in
                                   (reads, driver.bytes0) else None)
                    del driver
                    with db.open("a") as f:
                        f.write(json.dumps(row, separators=(",", ":")) + "\n")
                    print(pack, rep, sequence, policy, obs["read_pages"], obs["J_us"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scratch", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=HERE / "results/diagnostic")
    args = cli.parse_args()
    run(args.scratch, args.out)
