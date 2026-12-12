"""Freeze GPU planning inputs from the predeclared native calibration run and page check."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"kv-replay/kv_experiments"))
from gpu_calibrate import freeze, request_ownership
from e2 import bucket


def host_use_intervals(client, native):
    """Clip matched radix intervals to the same prior-input prefix known to the planner."""
    starts={e['rid']:e for e in native if e['event']=='p3b_l2_at_first_token'}
    changes=defaultdict(list)
    for e in native:
        if e['event']=='p3b_l2_follow':
            changes[e['rid']].append(e)
    proxy=request_ownership(native)
    prior={}
    rows=[]
    for req in (e for e in client if e['event']=='request'):
        sid,rid=req['sid'],req['rid']
        if not req['turn']:
            prior[sid]=req['input_tokens'];continue
        length=prior[sid]//64
        prior[sid]=req['input_tokens']
        target=min(length,req['actual_lcp_pages'])*64
        record=dict(sid=sid,rid=rid,turn=req['turn'],length_bucket=bucket(length),
                    measured_prefix_tokens=target,gpu_row_ownership_proxy_us=proxy.get(rid),
                    lower_us=0,upper_us=None)
        rows.append(record)
        e=starts.get(rid)
        if not e or not target:
            record['state']='unobserved';continue
        segments=[s for s in e['segments'] if s[1]<target]
        coverage=min(target,segments[-1][2]) if segments else 0
        record['observed_prefix_tokens']=coverage
        if not coverage:
            record['state']='incomplete_matched_path';continue
        held={s[0] for s in segments if s[3]=='held'}
        record.update(held_at_first_tokens=sum(min(s[2],target)-s[1] for s in segments if s[3]=='held'),
                      host_absent_tokens=sum(min(s[2],target)-s[1] for s in segments if s[3]=='absent'),
                      immediately_reclaimable_tokens=sum(min(s[2],target)-s[1] for s in segments if s[3]=='eligible'),
                      native_host_lock_tokens=sum(min(s[2],target)-s[1] for s in segments if s[4]>0))
        if not held:
            record['observed_prefix_upper_us']=0
            if coverage==target:
                record.update(state='zero_at_resume',upper_us=0)
            else:
                record['state']='incomplete_matched_path'
            continue
        lower=upper=0
        invalid=False
        for follow in changes[rid]:
            lb=max(0,(follow['lower_ns']-e['resume_ns'])//1000)
            ub=max(0,(follow['upper_ns']-e['resume_ns'])//1000)
            for node,start,end,state in follow['changed']:
                if node not in held:
                    continue
                held.remove(node)
                lower=max(lower,lb)
                upper=max(upper,ub)
                if state=='changed_node':
                    invalid=True
            if any(start<target for start,end in follow['right_censored']):
                lower=max(lower,ub)
        if invalid:
            record.update(state='changed_topology',lower_us=lower)
        elif held:
            record.update(state='right_censored',lower_us=lower)
        else:
            record.update(lower_us=lower,observed_prefix_upper_us=upper)
            if coverage==target:
                record.update(state='interval_observed',upper_us=upper)
            else:
                record['state']='incomplete_matched_path'
    return rows


def calibrate(runs, storage_path, output):
    baseline=json.loads((HERE/"config.json").read_text())
    measured=json.loads(storage_path.read_text())
    profile=freeze(runs,baseline,measured)
    folder=runs/profile["calibration_run"]/profile["calibration_attempt"]
    native=[json.loads(s) for s in (folder/"engine-io.jsonl").read_text().splitlines()]
    client=[json.loads(s) for s in (folder/"client.jsonl").read_text().splitlines()]
    if not any(e['event']=='p3b_l2_at_first_token' for e in native):
        raise ValueError('Native L2 eligibility telemetry missing from the calibration trial')
    host=host_use_intervals(client,native)
    out_dir=output.parent/'results'
    out_dir.mkdir(exist_ok=True,parents=True)
    (out_dir/'host_reclaim_by_request.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in host))
    profile['gpu_row_ownership_proxy_us_by_bucket']=profile['service_us_by_bucket']
    summary=[]
    estimates=[]
    for ix in range(3):
        group=[r for r in host if r['length_bucket']==ix]
        med_lb=median(r['lower_us'] for r in group)
        med_ub=median(r['upper_us'] if r['upper_us'] is not None else math.inf for r in group)
        finite=math.isfinite(med_ub)
        estimates.append(round(med_ub if finite else med_lb))
        summary.append(dict(count=len(group),states={s:sum(r['state']==s for r in group)
                            for s in sorted({r['state'] for r in group})},
                            median_lower_us=med_lb,median_upper_us=med_ub if finite else None,
                            planning_input='median interval upper endpoint' if finite else
                                           'median lower bound; upper endpoint censored'))
    profile['service_us_by_bucket']=estimates
    profile['host_reclaim_intervals']=summary
    profile['use_model']='From first native output until matched prior-input host segments first enter native write-through eviction eligibility or lose their physical allocation. First-token absence/eligibility contributes zero. Missing/censored upper endpoints stay unknown.'
    samples=[(e["at_ns"]-e["start_ns"])/1000 for e in native
             if e["event"]=="file_read" and e["logical_bytes"]==profile["observed_page_bytes"]]
    profile["timing_calibration"]="Native L2 observations on the calibration pack and effective 16-page batch time per page from the target storage calibration. GPU row spans are a separate diagnostic."
    profile["storage_calibration_source"]=str(storage_path.name)
    profile["native_file_get_count"]=len(samples)
    profile["native_file_get_median_us"]=median(samples) if samples else None
    output.write_text(json.dumps(profile,indent=2)+"\n")
    return profile


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=HERE/"runs")
    p.add_argument("--storage",type=Path,default=HERE.parent/"resource/results/calibration.json")
    p.add_argument("--output",type=Path,default=HERE/"target_gpu.json")
    args=p.parse_args()
    print(calibrate(args.runs,args.storage,args.output))
