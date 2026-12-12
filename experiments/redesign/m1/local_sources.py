"""Describe frozen test transitions and synthetic, equal-weight prefix demand.

Run with python -B experiments/redesign/m1/local_sources.py. All token fields
are page-equivalent estimates. We project private prefixes without cross-session
deduplication. A sample aligns the same transition index within N test chains,
without reconstructing wall-clock concurrency. Overlapping groups and repeated
rounds are dependent. Quantiles describe these samples, not uncertainty.
"""
import csv
import gzip
import hashlib
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def load_test(name):
    manifest = json.loads((DATA / f"{name}.manifest.json").read_text(encoding="utf-8"))
    payload = (DATA / f"{name}.json.gz").read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["file_sha256"]:
        raise ValueError(f"{name}: frozen input checksum mismatch")
    data = json.loads(gzip.decompress(payload))
    packs = data["sets"]
    counts = {key: len(pack) for key, pack in packs.items()}
    ids = [s["session_id"] for pack in packs.values() for s in pack]
    if counts != manifest["split_counts"] or len(set(ids)) != len(ids):
        raise ValueError(f"{name}: changed splits or repeated sessions")
    test = packs["test1"] + packs["test2"]
    if any(len(s["records"]) != data["depth"] for s in test):
        raise ValueError(f"{name}: incomplete chains")
    # Mix the held-out splits independently of lengths, gaps and outcomes.
    test.sort(key=lambda s: hashlib.sha256(s["session_id"].encode()).digest())
    return data, [s["records"] for s in test]


def percentile(ordered, p):
    """Linear interpolation between adjacent order statistics (type 7)."""
    i, remainder = divmod((len(ordered) - 1) * p, 100)
    if not remainder:
        return ordered[i]
    return ordered[i] + (ordered[i + 1] - ordered[i]) * remainder / 100


def group_totals(chains, n):
    """All cyclic starts give each session n appearances per round, or one at full N."""
    size = len(chains)
    if not 1 <= n <= size:
        raise ValueError("group size exceeds distinct sessions or is nonpositive")
    for row in zip(*chains, strict=True):
        total = sum(row[:n])
        yield total
        if n < size:
            for i in range(size - 1):
                total += row[(i + n) % size] - row[i]
                yield total


def describe(name):
    data, records = load_test(name)
    unit = data["page_tokens"]
    chains = [[r["n_pages"] * unit for r in chain] for chain in records]
    gaps = [r["gap_us"] for chain in records for r in chain]
    tokens = sorted(x for chain in chains for x in chain)
    size = len(chains)
    source = dict(dataset=data["dataset"], sessions=size, turns=len(gaps),
                  depth=data["depth"], page_tokens=unit,
                  gap_p50_s=statistics.median(gaps) / 1e6,
                  prefix_p50_tokens=percentile(tokens, 50), prefix_p95_tokens=percentile(tokens, 95),
                  source=data["source"], revision=data["revision"], gap_definition=data["gap"],
                  prefix_definition=data["pages"],
                  limitations="Selected test1+test2 six-transition chains, gaps in [0,60] s. "
                              "Full-page token equivalents only. Source tokenizers differ.")
    profiles = []
    for n in SIZES:
        if n > size:
            break
        totals = sorted(group_totals(chains, n))
        profiles.append(dict(dataset=data["dataset"], n=n, sessions=size,
                             groups=1 if n == size else size, samples=len(totals),
                             **{f"p{p}_tokens": percentile(totals, p) for p in (50, 90, 95, 99)},
                             mean_tokens=statistics.mean(totals),
                             grouping="Synthetic aligned rounds, overlapping cyclic groups by SHA256(session_id), "
                                      "private page-equivalent tokens, no observed concurrency"))
    return source, profiles


def main():
    sources, profiles = [], []
    for name in ("lmcache", "freeinference", "tracelab"):
        source, rows = describe(name)
        sources.append(source)
        profiles.extend(rows)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    for name, rows in (("local_sources", sources), ("local_profiles", profiles)):
        with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
