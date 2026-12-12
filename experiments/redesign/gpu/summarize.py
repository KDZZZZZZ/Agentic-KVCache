"""Separate client TTFT, lag after tool return, and native cache evidence."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
import yaml


def rows(path):
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1] if values else None


def avg(values):
    return mean(values) if values else None


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def describe(status_path, allow_partial=False):
    status=json.loads(status_path.read_text())
    if status.get("status")!="finished" and not (allow_partial and status.get('status')=='request_failures'):
        return None
    folder=status_path.parent
    events=list(rows(folder/"client.jsonl"))
    end=next(e for e in events if e["event"]=="trial_end")
    discovery=next(e for e in events if e["event"]=="discovery")
    warm=next(e for e in events if e["event"]=="warm_state")
    requests=[e for e in events if e["event"]=="request"]
    if not requests:
        return None
    resumed=[e for e in requests if e["turn"]]
    get_count=Counter()
    io_counts=Counter()
    for e in rows(folder/"engine-io.jsonl"):
        if e["event"]=="file_read":
            phase="timed" if e["at_ns"]//1000>=warm["at_us"] else "before_warm_state"
            get_count[phase]+=1
            io_counts[phase]+=e["logical_bytes"]
    times_from_send=[(r["first_us"]-r["sent_us"])/1000 for r in resumed]
    times_from_return=[(r["first_us"]-r["due_us"])/1000 for r in resumed]
    lags=[(r["sent_us"]-r["due_us"])/1000 for r in resumed]
    rid={r["rid"] for r in resumed}
    queues=[]
    with (folder/"server.log").open(encoding="utf-8",errors="replace") as log:
        for line in log:
            m=re.search(r"ReqTimeStats\(rid=([^,]+),.*?queue_duration=([\d.]+)ms",line)
            if m and m[1] in rid:
                queues.append(float(m[2]))
    actions=Counter((e["kind"],e["update"]["status"]) for e in events
                    if e["event"]=="action_end" and e["at_us"]>=warm["at_us"])
    action_errors=sum(v for (kind,result),v in actions.items() if result!="completed")
    # Earlier calibration clients reported a read-only HTTP 503 as a generic
    # control error; retain that original count and identify it from its text.
    legacy_unavailable=sum(e['event']=='control_error' and '503' in e.get('error','')
                           and 'In-flight cache copies' in e.get('error','') for e in events)
    hit_details=[r["meta"].get("cached_tokens_details") or {} for r in resumed]
    reported=[d for d in hit_details if "storage" in d]
    elapsed=(max(q["last_us"] for q in requests)-min(q["sent_us"] for q in requests))/1e6
    plans=[e for e in events if e["event"]=="plan"]
    result=dict(status["row"],attempt=folder.name,page_bytes=discovery["pool"]["page_bytes"],
                gpu_pool_tokens=discovery["pool"]["device_tokens"],host_pool_tokens=discovery["pool"]["host_tokens"],
                restores_measured=len(resumed),request_errors=end["request_failures"],
                control_errors=end["control_errors"],noncompleted_actions=action_errors,
                unavailable_residency_responses=sum(e['event']=='residency_unavailable' for e in events),
                missed_snapshot_ticks=end.get('missed_snapshot_ticks',legacy_unavailable),
                other_control_errors=end['control_errors']-legacy_unavailable,
                api_rejections_by_operation=json.dumps(dict(Counter(e['operation'] for e in events if e['event']=='api_rejection'))),
                requests_with_queue_time=len(queues),mean_queue_ms=avg(queues),
                mean_client_ttft_ms=avg(times_from_send),p95_client_ttft_ms=p95(times_from_send),
                mean_return_to_first_ms=avg(times_from_return),p95_return_to_first_ms=p95(times_from_return),
                mean_submit_lag_ms=avg(lags),max_submit_lag_ms=max(lags) if lags else None,
                mean_session_jct_s=avg([e["jct_us"]/1e6 for e in events if e["event"]=="session_end"]),
                generated_tokens_per_s=sum(q["output_tokens"] for q in requests)/elapsed,
                resumes_per_s=len(resumed)/elapsed,client_elapsed_s=elapsed,
                solver_calls=len(plans),solver_total_ms=sum(e["duration_us"] for e in plans)/1000,
                timed_gets=get_count["timed"],timed_file_bytes=io_counts["timed"],
                earlier_gets=get_count["before_warm_state"],earlier_file_bytes=io_counts["before_warm_state"],
                resumes_with_tier_report=len(reported),
                resumes_with_storage_hit=sum(d["storage"]>0 for d in reported),
                resumed_device_hit_tokens=sum(d.get("device",0) for d in reported),
                resumed_host_hit_tokens=sum(d.get("host",0) for d in reported),
                resumed_storage_hit_tokens=sum(d["storage"] for d in reported),
                process_read_bytes_after_prime=status.get("process_read_bytes_after_prime"),
                completed_pins=actions["pin","completed"],completed_prefetches=actions["prefetch","completed"],
                completed_demotes=actions["demote","completed"],
                action_status_counts=json.dumps({f"{k}.{s}":v for (k,s),v in sorted(actions.items())}),
                warm_sha256=fingerprint(warm["coverage"]),
                output_sha256=fingerprint(sorted((q["sid"],q["turn"],q["output_sha"]) for q in requests)),
                prior_lcp_sha256=fingerprint(sorted((q["sid"],q["turn"],q["actual_lcp_pages"]) for q in resumed)),
                token_lengths_sha256=fingerprint(sorted((q["sid"],q["turn"],q["input_tokens"],q["output_tokens"])
                                                        for q in requests)))
    return result


def write_csv(path, data):
    with path.open("w",newline="",encoding="utf-8") as f:
        if data:
            writer=csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


def summarize(runs, output):
    output.mkdir(parents=True,exist_ok=True)
    data=[]
    partial=[]
    actual={}
    hardware_path=Path(__file__).resolve().parent.parent/'configs/hardware/local_4070tis.yaml'
    specification=yaml.safe_load(hardware_path.read_text(encoding='utf-8'))
    for status in sorted(runs.glob("*/attempt-*/status.json")):
        record=describe(status)
        if record is None:
            incomplete=describe(status,allow_partial=True)
            if incomplete:
                partial.append(dict(run_id=incomplete['run_id'],attempt=incomplete['attempt'],
                    expected_resumes=incomplete['restores'],successful_resumes=incomplete['restores_measured'],
                    failed_session_streams=incomplete['request_errors'],missed_snapshot_ticks=incomplete['missed_snapshot_ticks'],
                    timed_file_gets=incomplete['timed_gets'],timed_file_bytes=incomplete['timed_file_bytes'],
                    before_warm_file_gets=incomplete['earlier_gets'],physical_L2_pages=incomplete['host_pool_tokens']//64,
                    physical_L1_tokens=incomplete['gpu_pool_tokens'],state='incomplete; excluded from comparisons'))
                if incomplete['phase']=='pilot':
                    from calibrate import host_use_intervals
                    folder=status.parent
                    intervals=host_use_intervals(rows(folder/'client.jsonl'),list(rows(folder/'engine-io.jsonl')))
                    (output/f"incomplete_l2_{folder.name}.jsonl").write_text(''.join(json.dumps(r)+'\n' for r in intervals))
        if record is not None:
            data.append(record)
            if record['phase'] in ('formal','pilot'):
                run_status=json.loads(status.read_text())
                server=run_status['server_info']
                if not (record['concurrency']==specification['pilot_agents'] and
                        server['page_size']==specification['page_tokens'] and
                        server['revision']==specification['model_revision'] and
                        server['tp_size']==specification['tensor_parallel_size'] and
                        server['dtype']=='bfloat16' and record['policy'] in specification['pilot_policies'] and
                        record['gpu_pool_tokens']==specification['l1_target_tokens'] and
                        (record['phase']!='formal' or record['pack'] in specification['pilot_packs'])):
                    raise ValueError(f"Observed engine differs from hardware manifest: {record['run_id']}")
                physical=dict(gpu_pool_tokens=record['gpu_pool_tokens'],host_pool_tokens=record['host_pool_tokens'],
                              host_pages=record['host_pool_tokens']//specification['page_tokens'],page_bytes=record['page_bytes'])
                if record['tier'] in actual and actual[record['tier']]!=physical:
                    raise ValueError(f"Physical pool changed across {record['tier']} trials")
                actual[record['tier']]=physical
            if record['phase']=='placement':
                events=list(rows(status.parent/'client.jsonl'))
                tests=[e for e in events if e['event']=='placement_competition']
                (output/'placement.json').write_text(json.dumps(tests,indent=2)+'\n')
            if record["phase"]=="debug":
                folder=status.parent
                events=list(rows(folder/"client.jsonl"))
                proof=next((e for e in events if e["event"]=="probe_verified"),None)
                if proof is not None:
                    done=next(e for e in events if e["event"]=="action_end"
                              and e["kind"]=="prefetch" and e["at_us"]<=proof["at_us"])
                    issued=next(e for e in events if e["event"]=="action_submit"
                                and e["message_id"]==done["message_id"])
                    reads=[e for e in rows(folder/"engine-io.jsonl") if e["event"]=="file_read"
                           and issued["at_us"]<=e["at_ns"]//1000<=done["at_us"]]
                    evidence=dict(run_id=record["run_id"],attempt=record["attempt"],
                                  native_actions=[(e["kind"],e["update"]["status"]) for e in events
                                                  if e["event"]=="action_end" and e["at_us"]<=proof["at_us"]],
                                  target_tokens=proof["target_tokens"],held_tokens=proof["protected_tokens"],
                                  after_demote_tokens=proof["after_demote_tokens"],
                                  after_prefetch_tokens=proof["after_prefetch_tokens"],
                                  file_gets_during_prefetch=len(reads),file_bytes_during_prefetch=sum(
                                      e["logical_bytes"] for e in reads),page_bytes=record["page_bytes"],
                                  two_agent_restores=record["restores_measured"],
                                  request_failures=record["request_errors"],control_errors=record["control_errors"])
                    if (evidence["file_gets_during_prefetch"]*64!=evidence["target_tokens"] or
                            evidence["file_bytes_during_prefetch"]!=len(reads)*evidence["page_bytes"]):
                        raise ValueError("Native instrumentation did not observe the requested file pages")
                    (output/"protocol.json").write_text(json.dumps(evidence,indent=2)+"\n")
    write_csv(output/"runs.csv",data)
    write_csv(output/'partial_runs.csv',partial)
    matrix=[]
    for pack in specification['pilot_packs']:
        for tier in ('loose','tight'):
            for policy in specification['pilot_policies']:
                key=f'formal_{tier}_{pack}_{policy}'
                attempts=sorted((runs/key).glob('attempt-*/status.json'))
                states=[json.loads(p.read_text())['status'] for p in attempts]
                matrix.append(dict(pack=pack,tier=tier,policy=policy,run_id=key,attempts=len(attempts),
                                   status='finished' if 'finished' in states else states[-1] if states else 'pending'))
    write_csv(output/'matrix.csv',matrix)
    grouped=defaultdict(list)
    for r in data:
        grouped[r["phase"],r["pack"],r["tier"]].append(r)
    pairs=[]
    for (phase,pack,tier), group in grouped.items():
        comparisons=dict(phase=phase,pack=pack,tier=tier,methods=len({r["policy"] for r in group}))
        for field in ("page_bytes","host_pool_tokens","gpu_pool_tokens","warm_sha256",
                      "token_lengths_sha256","prior_lcp_sha256","output_sha256"):
            comparisons["same_"+field]=len({r[field] for r in group})==1
        comparisons["complete_requests"]=all(r["restores"]==r["restores_measured"] and not r["request_errors"]
                                             for r in group)
        pairs.append(comparisons)
    write_csv(output/"pair_checks.csv",pairs)
    observed_policies=sorted({r['policy'] for r in data if r['phase']=='formal'})
    (output/'hardware.json').write_text(json.dumps(dict(specification='configs/hardware/local_4070tis.yaml',
         specification_sha256=hashlib.sha256(hardware_path.read_bytes()).hexdigest(),model=specification['model'],
         revision=specification['model_revision'],expected_policies=specification['pilot_policies'],
         completed_formal_policies=observed_policies,physical_pools_by_tier=actual),indent=2)+'\n')
    return data,pairs


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    arg.add_argument("--runs",type=Path,default=here/"runs")
    arg.add_argument("--output",type=Path,default=here/"results")
    opts=arg.parse_args()
    data,pairs=summarize(opts.runs,opts.output)
    print(f"{len(data)} complete trials in {len(pairs)} groups")
