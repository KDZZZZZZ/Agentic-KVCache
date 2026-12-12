"""Fetch public, revision-pinned inputs into an external working directory."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


ARCHIVE = Path(__file__).resolve().parents[2] / "kv-replay" / "kv_experiments"
LMCACHE = json.loads((ARCHIVE / "frozen" / "manifest.json").read_text(encoding="utf-8"))
FREE = json.loads((ARCHIVE / "results" / "freeinference_source.json").read_text(encoding="utf-8"))
WEEKS = ("2026-05-24_2026-05-30", "2026-05-31_2026-06-06", "2026-06-07_2026-06-13", "2026-06-14_2026-06-20")
FREE_HASHES = dict(zip(WEEKS, (
    'a045b793e1de0aed6e877f59e1699b6b496a55b9a522465eacfb9b8d7ad6e4d7',
    'bfb76d58fc23d5afe92bdb3f9503cf0c19cb983586744706f47b5f94bd0f2d69',
    '81c8642eed8141a6911d9321be96454d1620acf4d4e36faa50a80c8c59ca80c5',
    '1e3ee32ffe76fce288ea4b71c79fd6af34c97c7dc9bef3050269276ae370576f')))
TRACE_URL = "https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz"
TRACE_SHA = "9d265eae69a31cae203848bea936f018148eed7ca8bf56050c5abe96da0b4e6b"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files():
    for name, sha in LMCACHE["source_hashes"].items():
        if name.endswith(".parquet"):
            url = f"https://huggingface.co/datasets/{LMCACHE['dataset']}/resolve/{LMCACHE['dataset_sha']}/data/{name}"
        else:
            url = f"https://huggingface.co/{LMCACHE['tokenizer']}/resolve/{LMCACHE['tokenizer_sha']}/{name}"
        yield name, url, sha
    for week in WEEKS:
        url = f"https://huggingface.co/datasets/{FREE['dataset']}/resolve/{FREE['revision']}/release/{week}/processed/requests.parquet"
        yield f"free-{week}.parquet", url, FREE_HASHES[week]
    yield "syfi_coding_trace.jsonl.gz", TRACE_URL, TRACE_SHA


def fetch(entry, directory):
    name, url, expected = entry
    target = directory / name
    if target.is_file() and digest(target) == expected:
        return name, "cached"
    partial = directory / (name + '.download')
    if partial.is_file() and digest(partial) == expected:
        partial.replace(target)
        return name, target.stat().st_size
    with partial.open('ab') as output:
        total = None
        while total is None or output.tell() < total:
            start = output.tell()
            end = start + 8 * 1024 * 1024 - 1
            for attempt in range(7):
                try:
                    response = requests.get(url, params={'window':f'{start}-{end}', 'retry':attempt},
                                            headers={'Range':f'bytes={start}-{end}'}, timeout=(15,80))
                    response.raise_for_status()
                    if response.status_code == 206:
                        span, size = response.headers['Content-Range'].split()[1].split('/')
                        lo, hi = map(int,span.split('-'))
                        total = int(size)
                        if lo != start or hi != min(end,total-1) or len(response.content) != hi-lo+1:
                            raise ValueError(f'unexpected interval for {name}')
                    elif start == 0 and response.status_code == 200:
                        total = len(response.content)
                    else:
                        raise ValueError(f'source stopped honoring ranges for {name}')
                    output.write(response.content)
                    output.flush()
                    break
                except (requests.RequestException, ValueError) as exc:
                    if attempt == 6:
                        raise
                    print(f'{name} retrying offset {start}: {type(exc).__name__}',flush=True)
                    time.sleep(min(2**attempt,12))
    if digest(partial) != expected:
        raise ValueError(f'incomplete or mismatched SHA-256 for {name}')
    partial.replace(target)
    return name, target.stat().st_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument('--only', nargs='+', help='source filenames to fetch')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as workers:
        from concurrent.futures import as_completed
        sources = sorted(files(), key=lambda item: item[0].startswith("train-"))
        if args.only:
            sources = [item for item in sources if item[0] in args.only]
        pending = [workers.submit(fetch, item, args.directory) for item in sources]
        for task in as_completed(pending):
            print(*task.result(), flush=True)
