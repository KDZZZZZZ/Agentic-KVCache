"""Read-only P3b client audit. Run python -B ttft_audit.py, with no server.

Quantiles use nearest ranks. Each pair matches the same session and turn.
Session outcomes compare six-turn sums. Positive saved_us favors Rank-Frontier.
"""

import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from audit_p3 import LAB, NEW, OLD, OUT, Baseline, digest, read_result, sha, write

FRONT = "Rank-Frontier"
EXTERNAL = ("MDD", "CacheWise", "TripleKV", "Native")
Waits = dict[tuple[int, int], int]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def recover(data, n, outputs, total):
    replies = {r["rid"]: r for r in data["replies"]}
    check(len(replies) == len(data["replies"]) == 7 * n, "duplicate or missing replies")
    ids = {key: r["ids"] for key, r in replies.items()}
    check(digest(ids) == data["output_sha256"] == outputs, "output hash mismatch")
    waits: Waits = {}
    gaps: Waits = {}
    for session in range(n):
        prev = data["barrier"]["anchor"]
        for turn in range(7):
            rid = f"chain-s{session}-{turn}"
            check(rid in replies and len(ids[rid]) == 8, f"incomplete {rid}")
            r = replies[rid]
            times = [r[k] for k in ("due", "sent", "first", "finished")]
            check(all(type(t) is int for t in times) and times == sorted(times), rid)
            check(prev <= r["due"] if turn else prev == r["due"], rid)
            if turn:
                waits[session, turn] = r["first"] - r["due"]
                gaps[session, turn] = r["due"] - prev
            prev = r["finished"]
    check(sum(waits.values()) == total, "TTFT mismatch")
    return waits, gaps


def distribution(samples):
    ordered = sorted(samples)
    count = len(ordered)
    total = sum(ordered)
    return dict(
        recoveries=count,
        first_us=total,
        mean_us=round(total / count, 3),
        **{f"p{q}_us": ordered[(count * q - 1) // 100] for q in (50, 95, 99)},
        max_us=ordered[-1],
    )


def paired(front: Waits, ref: Waits):
    check(front.keys() == ref.keys(), "unmatched recoveries")
    sessions = sorted({s for s, _ in front})

    def values(sample, turn):
        if turn == "session":
            return [sum(sample[s, t] for t in range(1, 7)) for s in sessions]
        return [sample[k] for k in front if turn == "all" or k[1] == turn]

    for turn in (*range(1, 7), "all", "session"):
        a, b = values(front, turn), values(ref, turn)
        diff = [y - x for x, y in zip(a, b, strict=True)]
        yield dict(
            turn=turn,
            pairs=len(diff),
            wins=sum(d > 0 for d in diff),
            ties=diff.count(0),
            losses=sum(d < 0 for d in diff),
            front_us=sum(a),
            ref_us=sum(b),
            saved_us=sum(diff),
            front_p99_us=distribution(a)["p99_us"],
            ref_p99_us=distribution(b)["p99_us"],
        )


def client(base, archive, manifest, n, method):
    if method in base.lock["policies"]:
        metrics = base.rows["b", n, method]
        raw = archive.read(
            f"shared-six/{metrics['run']}/{metrics['attempt']}/requests.json"
        )
        expected = metrics["raw"]["requests.json"]
    else:
        entry = manifest["results"][f"{method}/{n}"]
        root = LAB / "unified/runs/v1-candidates"
        folder = (root / entry["folder"] / str(n)).resolve()
        check(folder.is_relative_to(root.resolve()), "invalid candidate path")
        record = folder / "result.json"
        check(sha(record) == entry["sha256"], "changed result")
        data = json.loads(record.read_bytes())
        identity = data["identity"]
        common = {k: v for k, v in identity.items() if k not in ("size", "input")}
        check(digest(common) == entry["folder"], "wrong candidate folder")
        required = dict(
            version="P3-v1",
            stage="b",
            release=manifest["release"],
            size=n,
            plugin=method,
            input=base.rows["b", n, "Ours"]["input"],
        )
        check(required.items() <= identity.items(), "wrong result identity")
        metrics = read_result(folder, identity)
        (key,) = (k for k in data["evidence"] if Path(k).name == "requests.json")
        raw = (folder / key).read_bytes()
        expected = data["evidence"][key]
    check(sha256(raw).hexdigest() == expected, "changed client evidence")
    base.compare("b", n, metrics)
    return json.loads(raw), metrics, expected


def main():
    base = Baseline()
    manifest = json.loads((OUT / "p3b.json").read_bytes())
    check(manifest["release"] == base.lock["release"]["sha256"], "wrong release")
    table = OUT / "p3b.csv"
    check(sha(table) == manifest["data"][table.name], "changed comparison")
    with table.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(int(r["n"]), r["method"]): r for r in rows}
    sizes = base.lock["sizes"]
    methods = (*base.lock["policies"], *OLD, *NEW)
    check(len(index) == len(rows) == len(sizes) * len(methods), "incomplete matrix")
    check(
        set(manifest["results"]) == {f"{m}/{n}" for n in sizes for m in OLD + NEW},
        "wrong candidate list",
    )
    totals, pairs = [], []
    with ZipFile(base.home / "evidence.zip") as archive:
        for n in sizes:
            samples = {}
            for method in methods:
                data, score, fingerprint = client(base, archive, manifest, n, method)
                row = index[n, method]
                check(
                    row["stage"] == "b"
                    and int(row["recoveries"]) == score["n"] == 6 * n
                    and int(row["first_us"]) == score["first_us"],
                    "wrong comparison row",
                )
                waits, gaps = recover(data, n, score["outputs"], score["first_us"])
                if method == "Ours":
                    reference = gaps
                check(gaps == reference, "session gaps changed")
                samples[method] = waits
                totals.append(
                    dict(
                        n=n,
                        method=method,
                        **distribution(waits.values()),
                        requests_sha256=fingerprint,
                    )
                )
            best = min(EXTERNAL, key=lambda m: sum(samples[m].values()))
            for ref in ("Ours", "Dynasearch-1T", best):
                for pair in paired(samples[FRONT], samples[ref]):
                    pairs.append(dict(n=n, method=FRONT, reference=ref, **pair))
    write("ttft_b.csv", totals)
    write("ttft_pairs_b.csv", pairs)
    print(
        len(totals),
        "verified waves,",
        sum(r["recoveries"] for r in totals),
        "recoveries",
    )


if __name__ == "__main__":
    main()
