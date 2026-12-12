"""Separate physical-prefix and FreeInference CPU diagnostics."""
import argparse
import csv
import gzip
import hashlib
import json
import random
import shutil
import statistics
import urllib.request
from collections import Counter,defaultdict
from math import inf
from pathlib import Path
from benchmark import replay as reference
from e1 import write_csv
from e2 import bucket,calibrate,load,one_snapshot,shape
from page import fixed,solve
from simulator import Turn,simulate,warm
from traces import lcp,sha

FREE_REV='1c66ec06dbe6c25e0810be1ae620cf591a5d21e0'
WEEK='2026-05-17_2026-05-23'
FREE_URL=f'https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/resolve/{FREE_REV}/release/{WEEK}/processed/requests.parquet'


def shared_replay(keys,jobs,cap,plan,d):
    """One live physical page per trie edge. Users/refcounts can overlap."""
    ids=range(len(jobs))
    prefix=list(plan.keep); refs=Counter()
    for i,k in enumerate(prefix): refs.update(keys[i][:k])
    starts=[None]*len(jobs); finished=set()
    now=0;lane=None;loads=0;peak=len(refs)
    while len(finished)<len(jobs):
        if lane and lane[0]==now:
            # Give the just-read page to its owner before attaching other users.
            _,i,key=lane;refs[key]+=1;prefix[i]+=1;lane=None
        for i in ids:
            if starts[i] is not None: continue
            while prefix[i]<len(keys[i]) and refs[keys[i][prefix[i]]]>0:
                refs[keys[i][prefix[i]]]+=1;prefix[i]+=1
            if prefix[i]==len(keys[i]) and jobs[i][2]<=now: starts[i]=now
        for i in ids:
            if starts[i] is not None and i not in finished and starts[i]+jobs[i][3]==now:
                finished.add(i)
                for key in keys[i]:
                    refs[key]-=1
                    if not refs[key]: del refs[key]
        if len(finished)==len(jobs):break
        if lane is None and len(refs)<cap:
            i=next((i for i in plan.order if prefix[i]<len(keys[i])),None)
            if i is not None:
                lane=(now+d,i,keys[i][prefix[i]]);loads+=1
        peak=max(peak,len(refs)+int(lane is not None))
        assert peak<=cap
        future=([lane[0]] if lane else [])+[j[2] for i,j in enumerate(jobs) if starts[i] is None and j[2]>now]
        future += [starts[i]+jobs[i][3] for i in ids if starts[i] is not None and i not in finished]
        if not future: return 'capacity_deadlock',None,loads,peak
        now=min(future)
    return 'complete',sum(t-j[2] for t,j in zip(starts,jobs)),loads,peak


def shared(d):
    packs=load();caps,u=calibrate(packs['cal']); rows=[]
    for pk in ('test1','test2','test3'):
        with gzip.open('frozen/'+pk+'.json.gz','rt') as stream:bundle=json.load(stream)[:12]
        seqs=shape(packs[pk][:12],u)
        for j in range(6):
            edges={};keys=[]
            for ss in bundle:
                ids=ss['turns'][j]['ids'];parent=-1;chain=[]
                for start in range(0,len(ids)-63,64):
                    edge=(parent,tuple(ids[start:start+64]))
                    parent=edges.setdefault(edge,len(edges));chain.append(parent)
                keys.append(chain)
            for tier,cap in caps.items():
                _,jobs,_=one_snapshot(seqs,j,cap)
                for policy in ('D','E'):
                    p=(solve(jobs,cap,d) if policy=='E' else fixed(jobs,cap,sorted(range(12),key=lambda i:jobs[i][2]),d))
                    for layout,keyset in [('shared',keys),('private',[[(i,k) for k in range(len(chain))] for i,chain in enumerate(keys)])]:
                        status,J,reads,peak=shared_replay(keyset,jobs,cap,p,d)
                        if layout=='private':
                            assert status=='complete' and J==reference(jobs,cap,p.order,p.keep,d)
                        rows.append(dict(pack=pk,turn=j,tier=tier,capacity=cap,policy=policy,layout=layout,
                                         logical_pages=sum(len(s) for s in keys),unique_pages=len(set(x for k in keyset for x in k)),
                                         status=status,J_us=J,physical_reads=reads,peak_pages=peak))
    write_csv('results/shared.csv',rows)


def secondary(path):
    import pyarrow.parquet as pq
    if not path.exists():
        with urllib.request.urlopen(FREE_URL,timeout=120) as src,path.open('wb') as out:
            shutil.copyfileobj(src,out,1024*1024)
    by_session=defaultdict(list)
    cols=['session_id','step','start_ms','end_ms','step_trigger','block_ids']
    # Process each nested block vector once, retain only the current predecessor.
    last={};row_count=0
    for batch in pq.ParquetFile(path).iter_batches(columns=cols,batch_size=16):
        for row in batch.to_pylist():
            sid=row['session_id'];row_count+=1
            prev=last.get(sid);last[sid]=row
            valid=False
            if prev is not None and prev['end_ms'] is not None and row['start_ms'] is not None and row['end_ms'] is not None:
                a=prev['block_ids'] or [];b=row['block_ids'] or []
                gap=row['start_ms']-prev['end_ms'];use=row['end_ms']-row['start_ms']
                common=lcp(a,b)
                # A final incomplete tiktoken block is excluded before the tool returns.
                valid=(row['step_trigger']=='tool' and 0<=gap<=60000 and use>=0 and len(a)>1
                       and common>=len(a)-1 and row['step']>prev['step'])
            by_session[sid].append((len(a)-1,round(gap*1000),round(use*1000)) if valid else None)
    for depth in (6,3,1):
        choices={}
        for sid,seq in by_session.items():
            for i in range(len(seq)-depth+1):
                if all(seq[i:i+depth]):
                    choices[sid]=seq[i:i+depth]
                    break
        if len(choices)>=32:break
    if len(choices)<8:raise ValueError('too few independent sessions')
    ids=sorted(choices);random.Random(20261210).shuffle(ids);w=min(12,len(ids)//4)
    groups=[ids[i::4][:w] for i in range(4)]
    cal=[choices[s] for s in groups[0]]
    u=round(statistics.median(t[2] for seq in cal for t in seq))
    sz=statistics.median(sum(ss[i][0] for ss in cal) for i in range(depth))
    rows=[];manifest=[]
    for k,group in enumerate(groups):
        for s in group:
            for i,(n,g,h) in enumerate(choices[s]):
                manifest.append(dict(pack=k,sid=s,turn=i,prior_blocks=n,gap_us=g,use_proxy_us=h))
        if k==0:continue
        seqs=[[Turn(n,g,u,h) for n,g,h in choices[s]] for s in group]
        for mult in (0.55,0.9,1.25):
            cap=round(sz*mult)
            for delta in (100,500,1000): # deliberate sensitivity, not Qwen page bandwidth
                for policy in ('A','B','D','E'):
                    status='oversized_request' if any(t.pages>cap for ss in seqs for t in ss) else 'complete'
                    out=simulate(seqs,cap,delta,policy,mode='soft') if status=='complete' else {}
                    rows.append(dict(pack=k,concurrency=w,depth=depth,capacity_blocks=cap,pressure=mult,
                                     block_us=delta,policy=policy,status=status,J_us=out.get('J_us'),
                                     reads=out.get('read_pages'),recoveries=out.get('recoveries')))
    write_csv('results/freeinference.csv',rows)
    write_csv('results/freeinference_sessions.csv',manifest)
    Path('results/freeinference_source.json').write_text(json.dumps(dict(dataset='harvardMadsys/freeinference_agentic_trace',
        url=FREE_URL,revision=FREE_REV,source_sha256=sha(path),week=WEEK,license='CC-BY-4.0',rows=row_count,
        sessions=len(by_session),eligible=len(choices),sessions_per_pack=w,depth=depth,estimate_us=u,
        unit='one 16-token tiktoken chain block',use_proxy='request end_ms - start_ms'),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--free',type=Path)
    a=p.parse_args()
    if a.free:secondary(a.free)
    else:shared(json.loads(Path('results/hicache_calibration.json').read_text())['baseline_page_us'])
