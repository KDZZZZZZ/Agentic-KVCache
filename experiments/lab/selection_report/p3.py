"""Offline P3 file-read and timing audit. Run from experiments/lab as a module."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from p3_v1.baseline import Baseline, HERE
from p3_v1.runner import digest, read_result, require
from p3_v1.runtime import activate, sha
from p3_v1.scale import ROOT, INPUTS, METHODS, SUPPLEMENTS

OUT = Path(__file__).resolve().parent
ARCHIVE = HERE.parent.parent / "time-domain/first-action/results"
RUNS = HERE.parent / "unified/runs"
ALIASES = {"MDD": "MDD-Base", "Native": "A", "TripleKV": "TripleKV-Oracle"}


def page_ids(sessions, page):
    """Identity is the private session plus the exact prefix through that page."""
    ids = {}
    total = 0
    for session in sessions:
        trie: dict[tuple[int, tuple], int] = {}
        for turn, length in enumerate(session["targets"], 1):
            tokens = session["inputs"][turn-1]
            require(tokens[:length*page] == session["inputs"][turn][:length*page], "wrong paired prefix")
            parent, pages = -1, []
            for i in range(length):
                block = tuple(tokens[i*page:(i+1)*page])
                require(len(block) == page, "short page")
                parent = trie.setdefault((parent, block), total + len(trie))
                pages.append(parent)
            ids[session["key"], turn] = pages
        total += len(trie)
    return ids, total


def records(log):
    # Each whole stream has a sealed SHA-256. Do not deserialize large planning
    # snapshots a second time for an audit of file receipts.
    tags = tuple(b'{"kind":"' + k + b'"' for k in
                 (b"suspend", b"return", b"ready", b"admit", b"issue", b"publish", b"evict", b"complete"))
    with gzip.open(log, "rb") as stream:
        for line in stream:
            if line.startswith(tags):
                yield json.loads(line)


def count_reads(events, ids, stage):
    sums: Counter[str] = Counter()
    ever, local, timely, ready, admitted, returned = set(), set(), set(), set(), set(), set()
    active: dict[str, tuple[str, int]] = {}
    due: dict[tuple[str, int], int] = {}
    publications: dict[tuple[str, int], int] = {}
    ticket = None
    for e in events:
        kind, key = e["kind"], e.get("key")
        if kind == "complete":
            sums["complete"] += 1
            continue
        if kind == "evict":
            if e["tier"] == "host" and key in active:
                before = e["before"]
                for i in range(before - e["count"], before):
                    timely.discard((active[key], i))
            continue
        if kind == "suspend":
            kt = key, e["turn"]
            require(kt not in due and len(ids[kt]) == e["pages"], "wrong number of pages")
            active[key], due[kt] = kt, e["due"]
            continue
        kt = active[key]
        require(e.get("turn", kt[1]) == kt[1] and e.get("due", due[kt]) == due[kt], "turn mismatch")
        if kind == "return":
            require(kt not in returned, "duplicate return")
            returned.add(kt)
            sums["timely"] += sum((kt, i) in timely for i in range(len(ids[kt])))
        elif kind == "ready" and kt not in ready:
            ready.add(kt)
            sums["ready_us"] += e.get("wall_us", e["at"]) - due[kt]
        elif kind == "admit":
            require(kt in ready and kt not in admitted, "incorrect admission")
            admitted.add(kt)
            sums["admission_us"] += e["at"] - due[kt]
            sums["no_get"] += kt not in publications
        elif kind == "issue":
            require(ticket is None and e["ticket"] == sums["gets"] + 1, "duplicate issue")
            ticket = e
        elif kind == "publish":
            if ticket is None or not all(ticket[k] == e[k] for k in ("ticket", "key", "start", "count")):
                raise ValueError("unmatched GET")
            start = e["get_start_us"] if stage == "b" else ticket["at"]
            end = e["wall_us"] if stage == "b" else e["at"]
            require(ticket["at"] <= start <= end and kt not in admitted, "bad transfer interval")
            early = start < due[kt]
            count = ticket["count"]
            sums["gets"] += 1
            sums["read"] += count
            sums["early_start"] += count * early
            sums["on_time"] += count * (end <= due[kt])
            sums["stale_prefetch"] += int(not ticket["demand"] and not early)
            # In the logical event loop, arrivals are emitted before the GET
            # completion at the very same tick. These pages incurred no delay.
            if stage == "a" and kt in returned and end == due[kt]:
                sums["timely"] += count
            if end > due[kt]:
                require(publications.get(kt, -1) <= due[kt], "multiple late publications in one turn")
                sums["late"] += count
                sums["late_turns"] += 1
                sums["before_get_us"] += max(0, start - due[kt])
                sums["wait_get_turns"] += start > due[kt]
            publications[kt] = end
            for i in range(e["start"], e["start"] + count):
                pid = ids[kt][i]
                if (kt, i) in local:
                    sums["within"] += 1
                elif pid in ever:
                    sums["across"] += 1
                ever.add(pid)
                local.add((kt, i))
                if end <= due[kt]:
                    timely.add((kt, i))
            ticket = None
    require(ticket is None and sums["complete"] == 1 and ready == admitted == returned == set(ids),
            "incomplete wave")
    sums["unique"] = len(ever)
    sums["need"] = sum(map(len, ids.values()))
    require(sums["read"] == sums["unique"] + sums["within"] + sums["across"]
            and sums["read"] == sums["on_time"] + sums["late"]
            and sums["timely"] <= sums["on_time"] <= sums["early_start"]
            and sums["before_get_us"] <= sums["ready_us"], "inconsistent page or time accounting")
    return sums


def sources(base, stage, n):
    if n in base.lock["sizes"]:
        for name in base.lock["policies"]:
            row = base.rows[stage, n, name]
            if stage == "a":
                log = RUNS / "shared-host" / row["log"]
                require(sha(log) == row["sha256"], "changed A control")
            else:
                log = RUNS / "shared-six" / row["run"] / row["attempt"] / "events.jsonl.gz"
                for f in ("requests.json", "events.jsonl.gz", "drained.json"):
                    require(sha(log.with_name(f)) == row["raw"][f], "changed B control")
            yield name, row, log
        index = json.loads((ARCHIVE / f"p3{stage}.json").read_bytes())
        require(index["release"] == base.lock["release"]["sha256"], "wrong archive")
        for label, entry in index["results"].items():
            name, size = label.split("/")
            if int(size) == n:
                yield candidate(RUNS / "v1-candidates" / entry["folder"] / size, entry, stage, n, name)
    else:
        for name in METHODS + SUPPLEMENTS:
            report = "scale-v1" if name in METHODS else "scale-v1-" + name.lower()
            index = json.loads((HERE / "results" / report / "manifest.json").read_bytes())
            require(index["parent"] == base.lock, "wrong scale controls")
            folder = ROOT / stage / str(n) / name
            entry = index["results"][(folder / "result.json").relative_to(ROOT).as_posix()]
            yield candidate(folder, entry, stage, n, name)


def candidate(folder, entry, stage, n, name):
    path = folder / "result.json"
    require(sha(path) == entry["sha256"], "changed candidate record")
    record = json.loads(path.read_bytes())
    key = record["identity"]
    require((key["plugin"], key["stage"], key["size"]) == (name, stage, n), "wrong candidate")
    if "folder" in entry:
        require(digest({k: v for k, v in key.items() if k not in ("size", "input")}) == entry["folder"],
                "candidate version mismatch")
    else:
        require(key == entry["identity"], "scale identity mismatch")
    log, = [folder / f for f in record["evidence"] if f.endswith("events.jsonl.gz")]
    return name, read_result(folder, key), log


def timing(log, group, m):
    from unified.audit.chain import client_turns
    data = json.loads(log.with_name("requests.json").read_bytes())
    restores = client_turns(group, data, data["barrier"])
    initial = sum(r["first"] - r["due"] for r in data["replies"] if r["rid"].endswith("-0"))
    first = sum(r.first - r.due for r in restores.values())
    require(first == int(m["first_us"]) and data["output_sha256"] == m["outputs"], "TTFT mismatch")
    return dict(restore_ttft_s=first/1e6, initial_ttft_s=initial/1e6, all_ttft_s=(first+initial)/1e6,
                admit_first_s=(first-int(m["admission_us"]))/1e6, peak_pending=int(m["peak_pending"]),
                peak_missing=int(m["peak_missing"]), wanted_pages=int(m["wanted_pages"]),
                accepted_pages=int(m["accepted_pages"]))


def group_report(base, stage, n):
    from unified.protocols.trial import workload, engine
    from unified.protocols.copilot import PAGE
    group = workload(dict(pack="test1", tier="tight", size=n, max_running=16, admission="ready",
                          profile=base.gpu["options"]["profile"]))
    identity = engine.digest(group)
    ids, written = page_ids(group["sessions"], PAGE)
    rows = []
    outputs = set()
    for name, m, log in sources(base, stage, n):
        require(m["input"] == identity and int(m["n"]) == len(ids) == 6*n, "input drift")
        c = count_reads(records(log), ids, stage)
        require(c["read"] == int(m["read_pages"]) and c["ready_us"] == int(m["ready_us"])
                and c["admission_us"] == int(m["admission_us"]), "archived metric mismatch")
        if stage == "b":
            outputs.add(m["outputs"])
            require(c["within"] == int(m["reread_pages"]) and c["timely"] == int(m["all_timely_pages"]),
                    "reread or timely delivery differs")
            require(json.loads(log.with_name("drained.json").read_bytes())["storage_pages"] == written,
                    "unexpected number of stored pages")
        else:
            require(m["verified_pages"] == c["need"] and m["written_pages"] == written, "bad A pages")
        plans = int(m.get("decisions", m.get("decisions_verified")))
        rows.append(dict(stage=stage, size=n, method=ALIASES.get(name, name), recoveries=6*n,
                         ready_s=c["ready_us"]/1e6, before_read_s=c["before_get_us"]/1e6,
                         queue_s=(c["admission_us"]-c["ready_us"])/1e6,
                         plans=plans, mean_plan_ms=round(int(m["planning_ns"])/plans/1e6, 5),
                         demand_pages=c["need"], read_pages=c["read"], get_batches=c["gets"],
                         distinct_pages=c["unique"], within_turn_rereads=c["within"], cross_turn_rereads=c["across"],
                         reread_pct=round(100*c["within"]/c["read"], 4) if c["read"] else None,
                         no_get_turns=c["no_get"], no_get_pct=round(100*c["no_get"]/(6*n), 4),
                         early_start_pages=c["early_start"], timely_kept_pages=c["timely"],
                         timely_evicted_pages=c["on_time"]-c["timely"], inflight_pages=c["early_start"]-c["on_time"],
                         start_after_due_pages=c["read"]-c["early_start"], late_delivery_turns=c["late_turns"],
                         wait_for_read_turns=c["wait_get_turns"], stale_hints=c["stale_prefetch"],
                         **(timing(log, group, m) if stage == "b" else {})))
    require(len(rows) == len({r["method"] for r in rows}) == (16 if n <= 256 else 8)
            and len(outputs) == int(stage == "b"), "incomplete or unpaired cohort")
    metric = "restore_ttft_s" if stage == "b" else "ready_s"
    refs = {r["method"]: r for r in rows}
    for r in rows:
        for ref, key in (("MDD-Base", "mdd"), ("Ours", "ours")):
            r[f"gain_{key}_pct"] = round(100*(1-r[metric]/refs[ref][metric]), 4)
            if stage == "b":
                r[f"all_gain_{key}_pct"] = round(100*(1-r["all_ttft_s"]/refs[ref]["all_ttft_s"]), 4)
    return sorted(rows, key=lambda r: r[metric])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("a", "b"))
    stage = parser.parse_args().stage
    base = Baseline()
    rows = []
    with TemporaryDirectory() as tmp:
        activate(base, stage, Path(tmp))
        for n in (*INPUTS, *base.lock["sizes"]):
            batch = group_report(base, stage, n)
            print(stage, n, len(batch), "verified", flush=True)
            rows.extend(batch)
    with (OUT / f"p3{stage}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["size"]))


if __name__ == "__main__":
    main()
