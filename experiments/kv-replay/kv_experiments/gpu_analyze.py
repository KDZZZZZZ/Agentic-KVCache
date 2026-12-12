"""Summarize actual SGLang trials, validate paired warm state and reusable prefix."""
import argparse
import collections
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from e1 import write_csv
from e2 import bucket
from gpu_calibrate import request_ownership


def quantile(data,q):
    return sorted(data)[max(0,math.ceil(q*len(data))-1)] if data else None


def analyze(directory,out):
    out.mkdir(exist_ok=True,parents=True)
    rows=[];pairs=collections.defaultdict(list);uses=collections.defaultdict(list)
    for f in sorted(directory.glob('*/attempt-*/status.json')):
        s=json.loads(f.read_text());cfg=s['row'];folder=f.parent
        events=[json.loads(l) for l in (folder/'client.jsonl').read_text().splitlines()] if (folder/'client.jsonl').exists() else []
        requests=[e for e in events if e['event']=='request']
        resume=[r for r in requests if r['turn']>0]
        ttfts=[r['first_us']-r['due_us'] for r in resume]
        lag=[r['sent_us']-r['due_us'] for r in resume]
        errors=sum(e['event'] in ('request_failure','control_error','control_timeout','cleanup_error') for e in events)
        terminals=[e for e in events if e['event']=='action_end']
        disc=next((e for e in events if e['event']=='discovery'),{})
        warm=next((e for e in events if e['event']=='warm_state'),{})
        signature=lambda x: hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
        lcp=sorted((r['sid'],r['turn'],r['actual_lcp_pages']) for r in resume)
        outputs=sorted((r['sid'],r['turn'],r['output_sha']) for r in requests)
        ios=folder/'engine-io.jsonl'
        telemetry=[json.loads(l) for l in ios.read_text().splitlines()] if ios.exists() else []
        ownership=request_ownership(telemetry)
        use_spans=[ownership[r['rid']]/1000 for r in resume if r.get('rid') in ownership]
        tier_counts=[r['meta']['cached_tokens_details'] for r in resume
                     if isinstance(r.get('meta',{}).get('cached_tokens_details'),dict)]
        prior_sizes={};recomputed=[]
        for r in requests:
            if r['turn'] and isinstance(r.get('meta',{}).get('cached_tokens'),int):
                reusable=min(r['actual_lcp_pages']*64,prior_sizes[r['sid']])
                recomputed.append(max(0,reusable-r['meta']['cached_tokens']))
            prior_sizes[r['sid']]=r['input_tokens']
        preparation=next((e for e in events if e['event']=='cache_preparation'),{})
        read=[e for e in telemetry if e['event']=='file_read' and e['at_ns']//1000>=warm.get('at_us',0)]
        alloc=[e['tokens'] for e in telemetry if e['event']=='host_allocate' and e['at_ns']//1000>=warm.get('at_us',0)]
        waits=[e for e in events if e['event']=='observation']
        end={e['sid']:e['jct_us'] for e in events if e['event']=='session_end'}
        elapsed=(max(r['last_us'] for r in requests)-min(r['sent_us'] for r in requests)) if requests else 0
        p=disc.get('pool',{});key=(cfg['phase'],cfg['pack'],cfg['tier'])
        row=dict(run_id=cfg['run_id'],attempt=folder.name,phase=cfg['phase'],pack=cfg['pack'],tier=cfg['tier'],
                 policy=cfg['policy'],status=s['status'],expected=cfg['restores'],observed=len(resume),
                 errors=errors,control_refusals=sum(r['update']['status']!='completed' for r in terminals),
                 prefetch_submitted=sum(e['event']=='action_submit' and e['kind']=='prefetch' for e in events),
                 prefetch_completed=sum(r['kind']=='prefetch' and r['update']['status']=='completed' for r in terminals),
                 gpu_only_observations=sum(e['gpu_pages']==e['target_pages'] for e in waits),observations=len(waits),
                 ttft_mean_ms=statistics.mean(ttfts)/1000 if ttfts else None,
                 ttft_p95_ms=quantile(ttfts,.95)/1000 if ttfts else None,
                 kv_row_spans=len(use_spans),mean_kv_row_ms=statistics.mean(use_spans) if use_spans else None,
                 cache_details_resumes=len(tier_counts),
                 **{'cached_'+tier+'_tokens':sum(x.get(tier,0) or 0 for x in tier_counts) if tier_counts else None
                    for tier in ('device','host','storage')},
                 verified_prior_input_miss_tokens=sum(recomputed) if recomputed else None,
                 cache_state=preparation.get('mode'),primed_files=preparation.get('files'),
                 submit_lag_p95_ms=quantile(lag,.95)/1000 if lag else None,
                 **{f'ttft_le_{ms}ms':sum(v<=ms*1000 for v in ttfts) for ms in (1,5,10)},
                 avg_jct_s=statistics.mean(end.values())/1e6 if end else None,
                 output_tokens_per_s=sum(r['output_tokens'] for r in requests)*1e6/elapsed if elapsed else None,
                 restores_per_s=len(resume)*1e6/elapsed if elapsed else None,
                 logical_file_read_bytes=sum(e['logical_bytes'] for e in read) if ios.exists() else None,
                 process_read_bytes_including_prime=s.get('process_read_bytes'),
                 process_read_bytes_after_prime=s.get('process_read_bytes_after_prime'),alloc_calls=len(alloc),
                 max_alloc_tokens=max(alloc,default=None),host_tokens=p.get('host_tokens'),device_tokens=p.get('device_tokens'),
                 observed_page_bytes=p.get('page_bytes'),solver_ms=sum(e['duration_us'] for e in events if e['event']=='plan')/1000,
                 warm_hash=signature(warm['coverage']) if warm else '',lcp_hash=signature(lcp),output_hash=signature(outputs),
                 wall_s=s.get('wall_s'))
        rows.append(row)
        if s['status']=='finished' and len(resume)==cfg['restores']:pairs[key].append(row)
        if cfg['phase']=='pilot' and cfg['policy']=='A':
            previous={}
            for r in requests:
                if r['sid'] in previous:
                    index=bucket(previous[r['sid']]['input_tokens']//64)
                    uses[index].append(r['last_us']-r['first_us'])
                previous[r['sid']]=r
    if rows:
        write_csv(out/'runs.csv',rows)
    else:
        (out/'runs.csv').write_text('run_id,phase,pack,tier,policy,attempt,status,expected,observed\n')
    checks=[]
    for (phase,pk,tier),group in pairs.items():
        check=dict(phase=phase,pack=pk,tier=tier,methods=len(set(r['policy'] for r in group)))
        for k in ('host_tokens','device_tokens','warm_hash','lcp_hash','output_hash'):
            check['same_'+k]=len(set(r[k] for r in group))==1
        checks.append(check)
    if checks:
        write_csv(out/'pairs.csv',checks)
    else:
        (out/'pairs.csv').write_text('phase,pack,tier,methods,same_host_tokens,same_device_tokens,same_warm_hash,same_lcp_hash,same_output_hash\n')
    status=dict(attempts=len(rows),paired_groups=len(checks),complete=sum(r['status']=='finished' for r in rows),
          calibration_decode_span_proxy_us=[round(statistics.median(uses[i])) if uses[i] else None for i in range(3)],
          note='No mathematical zero or isolated KV stall is inferred from a client TTFT.')
    (out/'summary.json').write_text(json.dumps(status,indent=2))
    return status


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();print(analyze(a.runs,a.out))
