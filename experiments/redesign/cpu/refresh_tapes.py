"""CPU sensitivity check on P3a's observed ordinal page-delivery times."""
import csv
from itertools import product
import json
import sys
from unittest.mock import patch

from refresh_eval import (HERE, OUT, cpu, digest, label, original, prefix_solver, scheduling_variants,
                          simulator)

RESOURCE = HERE.parent / "resource"
sys.path.append(str(RESOURCE))
from diagnose import TapeDriver  # noqa: E402


def main():
    root = RESOURCE / "results"
    diag = root / "diagnostic"
    workload = HERE.parent / "data/lmcache.json.gz"
    manifest = json.loads((root / "run_manifest.json").read_text())
    assert digest(workload) == manifest["workload_sha256"]
    reference = json.loads((OUT / "manifest.json").read_text())
    for module in (prefix_solver, simulator, scheduling_variants, original, cpu):
        assert digest(module.__file__) == reference["source_sha256"][module.__name__]
    _, packs = cpu.load_dataset(workload)
    with (diag / "mechanism.csv").open(newline="") as f:
        previous = {(r["dataset"], r["pack"], int(r["repeat"]), r["source_policy"], r["policy"]):
                    int(r["J_us"]) for r in csv.DictReader(f) if r["batch"] == "16"}
    logs = {"original": root / "runs.jsonl", "diagnostic": diag / "runs.jsonl",
            "cachewise": diag / "cachewise/runs.jsonl"}
    records = []
    for name, path in logs.items():
        meta = path.with_name("manifest.json" if name == "diagnostic" else "run_manifest.json")
        config = json.loads(meta.read_text())["config_hash"]
        for raw in map(json.loads, path.read_text().splitlines()):
            if raw["tier"] != "tight":
                continue
            assert raw["status"] == "complete" and raw["config_hash"] == config
            assert (raw["capacity"], raw["page_us"], raw["agents"], raw["transition_index"]) == (992, 8796, 12, 3)
            key = (name, raw["pack"], raw["repeat"], raw["policy"])
            traces = [[s[3]] for s in packs[raw["pack"]][:12]]
            args = dict(traces=traces, capacity=raw["capacity"], delta=raw["page_us"],
                        mode="soft", profile="paired", batch=16)

            def replay(policy, refresh=False, order=False):
                driver = TapeDriver(raw["delivery_batches"], raw["page_us"])
                result = simulator.simulate(**args, policy=policy, driver=driver, respect_order=order,
                                            refresh_on_return=refresh)
                assert driver.cursor == result["read_pages"]
                return result

            baseline = {p: replay(p)["J_us"] for p in ("A", "CacheWise")}
            for arm in product((False, True), repeat=3):
                guard, refresh, order = arm
                solver = prefix_solver if guard else original
                with patch.object(scheduling_variants, "solve_with_prefixes", solver.solve_with_prefixes):
                    result = replay("Ours", refresh, order)
                if not any(arm):
                    old = result["J_us"]
                    if name != "cachewise":
                        for policy, cost in dict(baseline, Ours=old).items():
                            assert previous[(*key, policy)] == cost
                records.append(dict(source=name, pack=raw["pack"], repeat=raw["repeat"],
                                    clock=raw["policy"], arm=label(arm), J_us=result["J_us"],
                                    delta_v1_us=result["J_us"]-old, delta_A_us=result["J_us"]-baseline["A"],
                                    delta_CacheWise_us=result["J_us"]-baseline["CacheWise"],
                                    read_pages=result["read_pages"], return_replans=result.get("return_replans", 0),
                                    padded_pages=max(0, result["read_pages"]-raw["read_pages"])))
    assert len(records) == 36*8
    cpu.write_csv(OUT / "service_times.csv", records)
    cpu.write_json(OUT / "service_manifest.json", dict(
        runs=len(records), driver_sha256=digest(__file__), tape_sha256=digest(RESOURCE / "diagnose.py"),
        source_sha256={k: digest(p) for k, p in logs.items()},
        reference_manifest_sha256=digest(OUT / "manifest.json"),
        clock="CPU replay only, ordinal batch-average cost per page, padded at 8796 us per page"))


if __name__ == "__main__":
    main()
