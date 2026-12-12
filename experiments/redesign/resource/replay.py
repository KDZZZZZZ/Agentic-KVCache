"""P3a on the same physical host as P3b. Keep raw delivery times in microseconds."""
import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REDESIGN = HERE.parent
ARCHIVE = REDESIGN.parent / "kv-replay" / "kv_experiments"
sys.path.insert(0, str(ARCHIVE))
from disk import proc_reads
from paper_disk import HiCacheFile, HiCacheStorageConfig, RealDriver, envs
from simulator import Turn, simulate, warm


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def backing_files(scratch, sizes, page_bytes, model):
    scratch.mkdir(parents=True, exist_ok=True)
    config = HiCacheStorageConfig(0, 1, 0, 1, 0, 1, False, False, True, model)
    with tempfile.TemporaryDirectory(prefix="kv-p3a-", dir=scratch) as directory:
        with envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(directory):
            backend = HiCacheFile(config, file_path=directory)
            try:
                hashes = []
                rng = random.Random(27117)
                for idx in range(sum(sizes)):
                    page = bytearray(rng.randbytes(page_bytes))
                    hashes.append(hashlib.sha256(page).digest())
                    if not backend.set(f"page_{idx}", torch.frombuffer(page, dtype=torch.uint8)):
                        raise IOError(f"store failed for page {idx}")
                files = sorted(Path(directory).glob("*.bin"))
                if len(files) != sum(sizes):
                    raise IOError("storage layout disagrees with logical page count")
                for file in files:
                    with file.open("rb") as stream:
                        os.fsync(stream.fileno())
                yield backend, files, hashes
            finally:
                backend.close()


def calibrate(profile, model_config, scratch, dest):
    model = json.loads(model_config.read_text())
    head_dim = model.get("head_dim", model["hidden_size"] // model["num_attention_heads"])
    page_bytes = (2 * model["num_hidden_layers"] * model["num_key_value_heads"] *
                  head_dim * profile["kv_dtype_bytes"] * profile["page_tokens"])
    sizes = [max(profile["calibration_batch_pages"])]
    rows = []
    with backing_files(scratch, sizes, page_bytes, profile["model"]) as store:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as lane:
            lane.submit(lambda: None).result()
            rng = random.Random(419)
            for rep in range(5):
                pairs = [(n, mode) for mode in ("drop_hint", "warm") for n in profile["calibration_batch_pages"]]
                rng.shuffle(pairs)
                for batch, mode in pairs:
                    driver = RealDriver(*store, sizes, batch, lane, page_bytes=page_bytes,
                                        cold_hint=mode == "drop_hint", measure_delivery=True)
                    if mode == "warm":
                        driver.setup([0])
                        driver.start(0, 0, batch)
                        driver.advance(float("inf"))
                        driver.complete()
                        driver.trim(0, 0)
                        driver.delivery.clear()
                    driver.setup([0])
                    driver.start(0, 0, batch)
                    driver.advance(float("inf"))
                    driver.complete()
                    batch_data, = driver.delivery
                    assert batch_data["delivery_us"] >= 0
                    actual_bytes = proc_reads()
                    rows.append(dict(mode=mode, rep=rep, **batch_data,
                                     process_read_bytes=actual_bytes - driver.bytes0 if actual_bytes is not None else None))
    anchor = profile["resource_batch_pages"]
    times = [r["effective_us"] / r["pages"] for r in rows if r["mode"] == "drop_hint" and r["pages"] == anchor]
    write_json(dest, dict(backend="SGLang HiCacheFile / RealDriver", platform=platform.platform(),
                          torch=torch.__version__, model=profile["model"], model_revision=profile["model_revision"],
                          model_config_sha256=hashlib.sha256(model_config.read_bytes()).hexdigest(),
                          page_tokens=profile["page_tokens"], page_bytes=page_bytes,
                          storage=profile["storage_placement"], scratch=str(scratch),
                          mount=subprocess.run(['findmnt','-T',str(scratch),'-n','-o','SOURCE,FSTYPE,TARGET'],
                                               text=True,capture_output=True,check=True).stdout.strip(),
                          cache_note="DONTNEED is a guest hint. Kernel read_bytes is reported separately; host cache is uncontrolled.",
                          estimate="median submit-to-visible duration per page in a drop-hinted batch",
                          anchor_batch=anchor, baseline_page_us=max(1, round(statistics.median(times))), samples=rows))


def run(profile, workload, scratch, out, repetitions):
    cal = json.loads((out / "calibration.json").read_text())
    runtime_sources = [Path(__file__), REDESIGN.parent / 'prefix-study/prefix_solver.py',
                       REDESIGN / 'cpu/scheduling_variants.py',
                       *[ARCHIVE / f for f in ('page.py','simulator.py','policies.py','paper_policies.py','paper_disk.py','native_disk.py')]]
    source_digests = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in runtime_sources}
    cfg_hash = hashlib.sha256((out / "calibration.json").read_bytes() + workload.read_bytes() +
                              json.dumps([profile,source_digests], sort_keys=True).encode()).hexdigest()
    with gzip.open(workload, "rt", encoding="utf-8") as f:
        data = json.load(f)
    assert data["page_tokens"] == profile["page_tokens"] and cal["model"] == profile["model"]
    db = out / "runs.jsonl"
    observations = [json.loads(s) for s in db.read_text().splitlines()] if db.exists() else []
    if any(x["config_hash"] != cfg_hash for x in observations):
        raise ValueError("use a new output directory for a changed configuration")
    def case_key(x):
        return x["pack"], x["tier"], x["policy"], x["repeat"]
    done = {case_key(r) for r in observations}
    n = profile["pilot_agents"]
    j = 3
    calibration = data["sets"]["cal"][:n]
    cal_working_set = sum(s["records"][j]["n_pages"] for s in calibration)
    capacities = {"tight": round(.55 * cal_working_set), "ample": round(1.25 * cal_working_set)}
    write_json(out / 'run_manifest.json',dict(config_hash=cfg_hash,source_sha256=source_digests,
               workload_sha256=hashlib.sha256(workload.read_bytes()).hexdigest(),capacities=capacities,
               reference='sum of 12 calibration sessions at transition 4',anchor_page_us=cal['baseline_page_us'],
               repetitions=repetitions,storage=profile['storage_placement'],warm_start='same fixed write-through order'))
    for pack in profile["pilot_packs"]:
        sessions = data["sets"][pack][:n]
        if len(sessions) != n:
            raise ValueError("insufficient distinct agents")
        turns = [s["records"][j] for s in sessions]
        sizes = [t["n_pages"] for t in turns]
        traces = [[Turn(t["n_pages"], t["gap_us"], t["u_hat_us"], t["use_us"])] for t in turns]
        with backing_files(scratch, sizes, cal["page_bytes"], profile["model"]) as store:
            for rep in range(repetitions):
                for tier, cap in capacities.items():
                    policies = list(profile["pilot_policies"])
                    random.Random(f"KV/P3a/{pack}/{tier}/{rep}").shuffle(policies)
                    for policy in policies:
                        key = pack, tier, policy, rep
                        if key in done:
                            continue
                        row = dict(pack=pack, tier=tier, capacity=cap, policy=policy, repeat=rep,
                                   config_hash=cfg_hash, agents=n, transition_index=j, page_us=cal["baseline_page_us"],
                                   session_ids=[s["session_id"] for s in sessions])
                        if max(sizes) > cap:
                            row["status"] = "oversized_request"
                        else:
                            common=dict(batch=profile['resource_batch_pages'],mode='soft',profile='paired',
                                        initial=warm(sizes,cap),actions=True)
                            prediction=simulate(traces,cap,row['page_us'],policy,**common)
                            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as lane:
                                driver = RealDriver(*store, sizes, cap, lane, page_bytes=cal["page_bytes"],
                                                    measure_delivery=True)
                                obs = simulate(traces,cap,row['page_us'],policy,driver=driver,**common)
                                assert obs["read_pages"] == driver.reads and not any(driver.bufs)
                                actual_bytes = proc_reads()
                                row.update(status="complete", **obs, delivery_batches=driver.delivery,
                                           des_J_us=prediction['J_us'],des_p95_us=prediction['p95_us'],
                                           des_read_pages=prediction['read_pages'],
                                           logical_read_bytes=driver.reads * cal["page_bytes"],
                                           process_read_bytes=actual_bytes-driver.bytes0 if actual_bytes is not None and driver.bytes0 is not None else None)
                            del driver
                        with db.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(row, separators=(",", ":")) + "\n")
                        observations.append(row)
                        done.add(key)
                    print(pack, tier, "repeat", rep, "complete", flush=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["pack","tier","capacity","policy","repeat","status","J_us","des_J_us","p95_us","des_p95_us",
                  "read_pages","des_read_pages","logical_read_bytes","process_read_bytes"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in observations:
            writer.writerow(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["calibrate", "run"])
    parser.add_argument("--hardware", type=Path, default=REDESIGN / "configs/hardware/local_4070tis.yaml")
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument('--storage-label', help='actual backing placement when characterizing an additional mount')
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--workload", type=Path, default=REDESIGN / "data/lmcache.json.gz")
    parser.add_argument("--repetitions", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    hardware = yaml.safe_load(args.hardware.read_text())
    if args.storage_label:
        hardware['storage_placement']=args.storage_label
    if args.action == "calibrate":
        if not args.model_config:
            parser.error("calibrate requires --model-config")
        calibrate(hardware, args.model_config, args.scratch, args.out / "calibration.json")
    else:
        run(hardware, args.workload, args.scratch, args.out, args.repetitions)
