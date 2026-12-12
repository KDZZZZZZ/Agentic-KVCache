"""Export the frozen CPU and file-replay sources to a new, isolated directory."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
ARCHIVE = Path("kv-replay/kv_experiments")
CPU = Path("redesign/cpu")
RESOURCE = Path("redesign/resource")


def export(destination):
    dest = destination.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    targets = {ARCHIVE / "simulator.py": HERE / "simulator.py",
               Path("prefix-study/prefix_solver.py"): HERE / "prefix_solver.py"}
    # Keep the relative imports, source paths and original hash checks intact.
    for pattern in ("prefix-study/*.py", "kv-replay/kv_experiments/*.py",
                    "kv-replay/kv_experiments/frozen/turns.csv",
                    "kv-replay/kv_experiments/results/hicache_calibration.json",
                    "frozen-v1/*.py", "redesign/cpu/*.py", "redesign/cpu/diagnostic_protocol.md",
                    "redesign/resource/*.py", "redesign/resource/*.ps1", "redesign/data/*.json.gz",
                    "redesign/configs/hardware/*.yaml", "redesign/resource/results/*.json*",
                    "redesign/resource/results/diagnostic/*.json*",
                    "redesign/cpu/results/*/manifest.json", "redesign/cpu/results/*/cells/*.json",
                    "redesign/cpu/results/synthetic/runs.csv"):
        for src in EXPERIMENTS.glob(pattern):
            if (src.name.startswith(("refresh", "test_refresh")) or src.parent.name == "refresh"
                    or src == Path(__file__).resolve()):
                continue
            targets.setdefault(src.relative_to(EXPERIMENTS), src)
    for relative, source in targets.items():
        output = dest / relative
        output.parent.mkdir(exist_ok=True, parents=True)
        copyfile(source, output)
    for manifest in (CPU / "results/lmcache/manifest.json", RESOURCE / "results/run_manifest.json"):
        expected = json.loads((dest / manifest).read_text())["source_sha256"]
        for name, digest in expected.items():
            paths = [p for p in targets if p.name == name and "frozen-v1" not in p.parts
                     and (name != "run.py" or p.parent == CPU)]
            assert len(paths) == 1 and hashlib.sha256((dest / paths[0]).read_bytes()).hexdigest() == digest, name
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    print(export(cli.parse_args().destination))
