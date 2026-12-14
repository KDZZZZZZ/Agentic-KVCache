"""Decompose TTFT on the common monotonic clock without inferring transport waits.

Session timestamps are microseconds relative to the tool-wait barrier. Legacy
logs support sent-to-enqueue only. In v4 the header-write callback divides it
into two intervals; neither interval is itself connector queue time. The
engine interval is first enqueue through KV release. Requeues after the first
admission remain inside first-admission-to-first-token, never counted twice.
"""
from collections import defaultdict
from pathlib import Path
import re

from p3b_scale.demand.report_demand import cache_salt, peak

FORWARD = re.compile(r"ReqTimeStats\(rid=([^,]+),.*?output_len=(\d+),.*?forward_duration=([\d.]+)ms")
STAMPS = ("request_start_us", "queued_start_us", "queued_end_us", "create_start_us",
          "create_end_us", "reuse_us", "headers_sent_us")
PARTS = ("due_sent_us", "sent_enqueue_us", "sent_headers_us", "headers_enqueue_us",
         "enqueue_first_admit_us", "first_admit_first_us")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def forwards(path, wanted):
    data = {}
    with Path(path).open(encoding="utf8", errors="replace") as stream:
        for line in stream:
            hit = FORWARD.search(line)
            if hit and hit[1] in wanted:
                rid = hit[1]
                check(rid not in data and int(hit[2]) == wanted[rid], "Duplicate or mismatched server forward")
                data[rid] = round(float(hit[3]) * 1000)
    check(data.keys() == wanted.keys(), "Missing server forward")
    return data


def transport(row, sid, entry, release, request):
    check(row["sid"] == sid and all(type(row[k]) is int for k in
          ("sent_us", "request_start_us", "headers_sent_us", "at_us", "queue_us", "queue_count")),
          "Invalid client transport")
    check(all(row[k] is None or type(row[k]) is int for k in STAMPS), "Invalid transport timestamp")
    start, end = row["request_start_us"], row["headers_sent_us"]
    check(row["sent_us"] <= start <= end and end * 1000 <= entry <= release < (row["at_us"] + 1) * 1000,
          "Invalid transport timeline")
    if request is not None:
        check(request["sent_us"] == row["sent_us"] and request["last_us"] <= row["at_us"] <= request["at_us"],
              "Transport/request clock drift")
    check(row["queue_count"] == row["queue_us"] == 0 and row["queued_start_us"] is None
          and row["queued_end_us"] is None, "Inference connector queued")
    if row["reuse_us"] is not None:
        check(row["create_start_us"] is None and row["create_end_us"] is None and start <= row["reuse_us"] <= end,
              "Invalid connection reuse")
    else:
        check(row["create_start_us"] is not None and row["create_end_us"] is not None
              and start <= row["create_start_us"] <= row["create_end_us"] <= end, "Invalid connection creation")


def pools(client, wave, expected):
    pools = [e for e in client if e["event"] == "client_pools"]
    controls = [e for e in client if e["event"] == "client_control_summary"]
    traces = [e for e in client if e["event"] == "client_transport"]
    if not (pools or controls or traces or wave["dispatch"] == "demand-v4"):
        return {}
    check(len(pools) == len(controls) == 1, "Missing or duplicate client pool event")
    pool, stats = pools[0], controls[0]
    n = wave["n"]
    check(pool["inference_limit"] == n + 8 and pool["control_limit"] == 2 * n + 8
          and isinstance(pool["aiohttp_version"], str) and pool["aiohttp_version"], "Wrong client pools")
    check(type(stats["requests"]) is int and stats["requests"] > 0 and all(
        type(stats[k]) is int and stats[k] == 0 for k in
        ("queued_requests", "queue_count", "sum_queue_us", "max_queue_us", "open_queued")),
        "Control connector queued or unobserved")
    by_id = {t["rid"]: t for t in traces}
    check(len(traces) == len(by_id) == 2 * n and by_id.keys() == expected
          and all(pool["at_us"] <= t["sent_us"] <= t["at_us"] <= stats["at_us"] for t in traces),
          "Missing, duplicate or misordered client transport")
    positions = {id(e): i for i, e in enumerate(client)}
    check(all(positions[id(pool)] < positions[id(t)] < positions[id(stats)] for t in traces)
          and all(positions[id(by_id[e["rid"]])] < positions[id(e)] < positions[id(stats)]
                  for e in client if e["event"] == "request"), "Client events out of order")
    wave.update({k: pool[k] for k in ("inference_limit", "control_limit", "aiohttp_version")})
    wave.update({"control_" + k: stats[k] for k in
                 ("requests", "queued_requests", "queue_count", "sum_queue_us", "max_queue_us", "open_queued")})
    wave.update(transport_records=len(traces))
    return by_id


def audit(client, engine, wave, sessions, server_log):
    waits = [e for e in client if e["event"] == "tool_wait"]
    anchor, = {e["start_us"] for e in waits}
    namespace, = (e["context"]["namespace"] for e in client if e["event"] == "discovery")
    salts = {cache_salt(namespace, w["sid"]): w["sid"] for w in waits}
    requests = [e for e in client if e["event"] == "request"]
    timed = {e["sid"]: e for e in requests}
    check(len(sessions) == len(waits) == len(requests) == len(timed) == len(salts) == wave["n"]
          and timed.keys() == set(salts.values()), "Incomplete timed requests")
    warm: dict = {}
    entries, admits, releases = defaultdict(list), defaultdict(list), defaultdict(list)
    for e in engine:
        kind = e["event"]
        if kind == "p3b_enqueue" and e["sid"] in salts:
            rid, sid = e["rid"], salts[e["sid"]]
            if e["entry_ns"] < anchor * 1000:
                check(sid not in warm, "Duplicate warm request")
                warm[sid] = rid
            else:
                check(timed[sid]["rid"] == rid, "Unexpected timed engine request")
            entries[rid].append(e["entry_ns"])
        elif kind == "p3b_admit":
            admits[e["rid"]].append(e["admit_ns"])
        elif kind == "request_kv_released":
            releases[e["rid"]].append(e["at_ns"])
    expected = {rid: 1 for rid in warm.values()}
    expected.update({e["rid"]: e["output_tokens"] for e in requests})
    check(warm.keys() == timed.keys() and len(expected) == 2 * wave["n"], "Missing or duplicate warm/timed ID")
    service = forwards(server_log, expected)
    traces = pools(client, wave, expected.keys())
    client_spans, http_spans, engine_spans, admitted_spans = [], [], [], []
    for i, (w, s) in enumerate(zip(waits, sessions, strict=True)):
        sid = w["sid"]
        r = timed[sid]
        rid, prime = r["rid"], warm[sid]
        for key in (prime, rid):
            cycles = len(entries[key])
            check(cycles == len(admits[key]) and cycles >= 1 and (cycles == 1 or key == rid)
                  and len(releases[key]) in (1, cycles)
                  and all(a <= b for a, b in zip(entries[key], admits[key], strict=True))
                  and all(a <= b for a, b in zip(admits[key][:-1], entries[key][1:], strict=True))
                  and admits[key][-1] <= releases[key][-1], "Incomplete engine lifecycle")
            if len(releases[key]) > 1:
                check(all(a <= b <= c for a, b, c in zip(admits[key][:-1], releases[key][:-1],
                                                          entries[key][1:], strict=True)), "Invalid retraction")
            if traces:
                transport(traces[key], sid, entries[key][0], releases[key][-1], r if key == rid else None)
        due, sent, first, last = (r[k] for k in ("due_us", "sent_us", "first_us", "last_us"))
        entry, admit, end = entries[rid][0], admits[rid][0], releases[rid][-1]
        check(s["session"] == i and w["due_us"] == due and releases[prime][0] < anchor * 1000
              and due <= sent and sent * 1000 <= entry <= admit < (first + 1) * 1000
              and first <= last and end < (last + 1) * 1000 and first - due == s["return_first_us"],
              "Inconsistent generation timestamps")
        client_spans.append((sent, last))
        engine_spans.append((entry, end))
        for j, start in enumerate(admits[rid]):
            stop = releases[rid][j] if len(releases[rid]) > 1 else (entries[rid][1:] + [end])[j]
            admitted_spans.append((start, stop))
        t = traces.get(rid, {})
        header = t.get("headers_sent_us")
        if header is not None:
            http_spans.append((header, last))
        s.update(rid=rid, warm_rid=prime, warm_forward_us=service[prime], server_forward_us=service[rid],
                 first_admit_us=(admit - anchor * 1000) / 1000, kv_release_us=(end - anchor * 1000) / 1000,
                 first_us=first - anchor, last_us=last - anchor, due_sent_us=sent - due,
                 sent_enqueue_us=(entry - sent * 1000) / 1000,
                 sent_headers_us=header - sent if header is not None else None,
                 headers_enqueue_us=(entry - header * 1000) / 1000 if header is not None else None,
                 enqueue_first_admit_us=(admit - entry) / 1000, first_admit_first_us=(first * 1000 - admit) / 1000,
                 connector_queue_us=t.get("queue_us"), connector_queue_count=t.get("queue_count"))
        s.update({k: t[k] - anchor if t.get(k) is not None else None for k in STAMPS})
    for key in (*PARTS, "warm_forward_us", "server_forward_us"):
        wave["sum_" + key] = round(sum(s[key] for s in sessions), 3) if sessions[0][key] is not None else None
    split = ("sent_headers_us", "headers_enqueue_us") if traces else ("sent_enqueue_us",)
    total = round(sum(wave["sum_" + key] for key in ("due_sent_us", *split, "enqueue_first_admit_us",
                                                     "first_admit_first_us")), 3)
    check(total == wave["sum_return_first_us"], "TTFT stages disagree with measured total")
    wave.update(sum_stage_ttft_us=total, peak_client_inflight=peak(client_spans),
                peak_http_inflight=peak(http_spans) if traces else None, peak_engine_inflight=peak(engine_spans),
                peak_admitted_inflight=peak(admitted_spans), warm_forward_count=len(warm))
    wave["engine_over_100"] = wave["peak_engine_inflight"] > 100
    if traces:
        wave.update(inference_queue_count=sum(t["queue_count"] for t in traces.values()),
                    inference_sum_queue_us=sum(t["queue_us"] for t in traces.values()))
