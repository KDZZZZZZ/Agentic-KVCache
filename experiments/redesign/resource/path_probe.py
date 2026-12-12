"""Isolate the unbuffered file operations used by HiCacheFile on three local paths."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
from time import perf_counter_ns


HERE = Path(__file__).resolve().parent


def read_set(folder):
    """Use fresh handles as in _get_file. Hash verification is outside the timer."""
    files = sorted(folder.glob("*.bin"))
    expected = json.loads((folder / "index.json").read_text())
    if len(files) != len(expected) or not files:
        raise ValueError("Incomplete file set")
    size = files[0].stat().st_size
    buf = bytearray(size)
    elapsed = [0, 0, 0]
    for f in files:
        t0 = perf_counter_ns()
        with f.open("rb", buffering=0) as stream:
            if os.fstat(stream.fileno()).st_size != size:
                raise IOError(f)
            t1 = perf_counter_ns()
            n = stream.readinto(buf)
            t2 = perf_counter_ns()
        t3 = perf_counter_ns()
        if n != size or sha256(buf).hexdigest() != expected[f.name]:
            raise IOError(f)
        elapsed[0] += t1 - t0
        elapsed[1] += t2 - t1
        elapsed[2] += t3 - t2
    return dict(zip(("open_stat_us", "readinto_us", "close_us"),
                    [t / (1000 * len(files)) for t in elapsed]), total_us=sum(elapsed)/(1000*len(files)))


def windows_path(path):
    return subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()


def benchmark(out):
    config = json.loads((HERE / "results/calibration.json").read_text())
    guest = json.loads((HERE / "results/guest_ext4/calibration.json").read_text())
    batch, size = config["anchor_batch"], config["page_bytes"]
    paths = [Path(c["scratch"]) for c in (config, guest)]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
    with (tempfile.TemporaryDirectory(dir=paths[0]) as e,
          tempfile.TemporaryDirectory(dir=paths[1]) as guest_dir):
        shared, local = Path(e), Path(guest_dir)
        index = {}
        rng = random.Random(27117)
        for i in range(batch):
            payload = rng.randbytes(size)
            name = f"page_{i:02}.bin"
            index[name] = sha256(payload).hexdigest()
            for folder in (shared, local):
                with (folder/name).open("wb") as f:
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())
        for folder in (shared, local):
            (folder/"index.json").write_text(json.dumps(index))
        cmd = ["python.exe", "-B", windows_path(Path(__file__).resolve()), "--native", windows_path(shared)]

        def sample(route):
            if route == "windows_native":
                return json.loads(subprocess.check_output(cmd, text=True))
            path = local if route.startswith("ext4") else shared
            if route.endswith("hint"):
                for name in index:
                    with (path/name).open("rb") as f:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            else:
                read_set(path)
            return read_set(path)

        routes = ["windows_native", "wsl_e_warm", "wsl_e_hint", "ext4_warm", "ext4_hint"]
        sample("windows_native")
        rows = []
        for rep in range(8):
            rng.shuffle(routes)
            for position, route in enumerate(routes):
                rows.append(dict(route=route, repeat=rep, position=position, pages=batch,
                                 page_bytes=size, **sample(route)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for route in sorted(routes):
        print(route, {k: round(statistics.median(r[k] for r in rows if r["route"] == route), 2)
                      for k in rows[0] if k.endswith("_us")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, help="Read the exact same files from Python on Windows")
    parser.add_argument("--out", type=Path, default=HERE / "results/diagnostic/path.csv")
    args = parser.parse_args()
    if args.native:
        print(json.dumps(read_set(args.native)))
    else:
        benchmark(args.out)
