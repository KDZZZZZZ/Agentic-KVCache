"""Download the seven public GitHub Copilot partitions outside the repository."""

import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

CACHE = Path.home() / ".cache" / "kv-agent-m1" / "ghcp-coding-agent-2026"
RELEASE = "https://github.com/Azure/AzurePublicDataset/releases/download/ghcp-coding-agent-2026"
SHA = {
    1: "cacad69f23d3c87ac54d788fec3f8e9c84df82c0cc9638d693340423c14e68e9",
    2: "95b0450041095dbe88181b88841c64b1e42f55a0127aa7abe91c1c9d3b424240",
    3: "622a5b0742eeb196d69d9a5ee5f6457cf82d432ddc435b9eb76eb5bb4363f1d0",
    4: "fd81d45e0149cae10aa193f2c2536ae709a5eba61b5aa886e534587e80473028",
    5: "ababba256966dc8bb005c98fbb4b72faea5301e17dcd949fd5b69e71b8239c50",
    6: "9546e3fd156d379e2420b8a0ada496ff507cf74aab32b9fc97bd1b6b353fa182",
    7: "8b6da125b486aea3eb37c752adf6be14d61dd1e6a584f5967bca7077fafe8c3c",
}


def archive(day):
    return CACHE / f"date.2026-06-{day:02}.tar.gz"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(day):
    dst = archive(day)
    if dst.exists():
        if sha(dst) != SHA[day]:
            raise ValueError(f"Invalid local archive {dst}")
        return
    tmp = dst.with_suffix(".gz.part")
    for attempt in range(4):
        try:
            offset = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(
                f"{RELEASE}/{dst.name}", headers=headers, stream=True, timeout=(20, 90)
            ) as r:
                if r.status_code not in (200, 206):
                    raise OSError(f"HTTP {r.status_code} for {dst.name}")
                if r.status_code == 206 and not r.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-"
                ):
                    raise OSError("Range mismatch")
                with tmp.open("ab" if r.status_code == 206 else "wb") as out:
                    for chunk in r.iter_content(1024 * 1024):
                        out.write(chunk)
            if sha(tmp) != SHA[day]:
                raise OSError(f"SHA mismatch {dst.name}")
            tmp.replace(dst)
            print(dst.name, dst.stat().st_size, "SHA-256 OK", flush=True)
            return
        except (OSError, requests.RequestException) as exc:
            print(day, type(exc).__name__, str(exc)[:70], flush=True)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(fetch, [6, 1, 7, 2, 3, 4, 5]))
