"""Run the paired LMCache snapshot and event-driven closed-loop experiments."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from fractions import Fraction
from math import inf
from pathlib import Path
from benchmark import replay as reference
from e1 import write_csv
from frontier import capacity_floor, minimum_capacity, maximum_page_time, feasible
from page import fixed, lower_bound, solve
from simulator import Turn, simulate, warm

POLICIES=['A','B','C','D','E','SPT','MDD','Greedy-SRPT','EAGER-LFD','six-rule-adaptation']
TIERS=['ample','critical','tight']


def load():
    packs=defaultdict(lambda:defaultdict(list))
    for r in csv.DictReader(open('frozen/turns.csv')):
        packs[r['pack']][int(r['rank'])].append({k:int(r[k]) for k in
                      ('input_tokens','prescribed_output','pre_gap_us','prior_input_lcp')})
    return {p:[ss[k] for k in sorted(ss)] for p,ss in packs.items()}


def actual(t):
    # Controlled CPU service model, no GPU observations available.
    return 1000+1000*t['prescribed_output']


def bucket(n): return 0 if n<=96 else 1 if n<=192 else 2


def calibrate(cal):
    classes=defaultdict(list)
    for session in cal:
        for last,cur in zip(session,session[1:]):
            classes[bucket(last['input_tokens']//64)].append(actual(cur))
    u=[round(statistics.median(classes[k])) for k in range(3)]
    sets=[sum(s[j]['input_tokens']//64 for s in cal[:12]) for j in range(6)]
    size=statistics.median(sets)
    return {k:max(512,round(size*x)) for k,x in zip(TIERS,(1.25,.9,.55))},u


def shape(bundle,u,factor=1):
    seqs=[]
    for s in bundle:
        seq=[]
        for last,cur in zip(s,s[1:]):
            n=last['input_tokens']//64
            # Check leakage: the scheduler's known prior input must cover precisely
            # the same whole pages when the future input actually arrives.
            if n != cur['prior_input_lcp']//64: raise ValueError('prior-only assumption fails')
            seq.append(Turn(n,cur['pre_gap_us'],round(u[bucket(n)]*factor),actual(cur)))
        seqs.append(seq)
    return seqs


def one_snapshot(seqs,j,cap):
    obs=[s[j] for s in seqs]; n=[x.pages for x in obs]; hot=warm(n,cap)
    jobs=[(x.pages,r,x.gap,x.estimate) for x,r in zip(obs,hot)]
    return [[Turn(x.pages,x.gap,x.estimate,x.estimate)] for x in obs],jobs,hot


def save_run(rows,stage,seqs,jobs,hot,config,method,batch=1,mode='force',log=False):
    cap=config['capacity']; d=config['page_us']
    result=simulate(seqs,cap,d,method,batch,mode,hot,actions=log)
    events=result.pop('events')
    if stage=='snapshot' and method in ('D','E') and batch==1 and mode=='force':
        p=solve(jobs,cap,d) if method=='E' else fixed(jobs,cap,sorted(range(len(jobs)),key=lambda i:jobs[i][2]),d)
        assert result['J_us']==reference(jobs,cap,p.order,p.keep,d), (method,config,result['J_us'],p)
    if log:
        Path(f"results/events_{stage}_{method}.json").write_text(json.dumps(events))
    rows.append(dict(stage=stage,**config,policy=method,batch=batch or 'whole',retention=mode,
                     lower_us=lower_bound(jobs,cap,d) if jobs else '',**result))


def run(baseline,output):
    packs=load()
    caps,u=calibrate(packs['cal'])
    configs=dict(capacity=caps,service_us_by_bucket=u,page_us=baseline,
          use_model='actual_us=1000+1000*prescribed_output_tokens; bucket medians from cal only',
          bands='previous input pages <=96, <=192, >192',l1_pages=0,
          warmup='write-through initial requests with oldest-prefix eviction in frozen session order')
    Path('results/cpu_config.json').write_text(json.dumps(configs,indent=2))
    rows=[];front=[];errors=[]
    for pack,sessions in packs.items():
        if pack=='cal': continue
        for n in (8,12,16,20):
            seqs=shape(sessions[:n],u)
            for tier,m in caps.items():
                for bw in (0.5,1,2):
                    d=max(1,round(baseline/bw))
                    base=dict(pack=pack,concurrency=n,tier=tier,capacity=m,bw_x=bw,page_us=d,
                              snapshot_turn=-1,u_factor=1)
                    for method in POLICIES:
                        save_run(rows,'closed',seqs,None,None,base,method,mode='soft',
                                 log=(pack=='test1' and n==12 and tier=='critical' and bw==1 and method=='E'))
                    for j in range(6):
                        snap,jobs,hot=one_snapshot(seqs,j,m)
                        conf=dict(base,snapshot_turn=j)
                        for method in POLICIES:
                            save_run(rows,'snapshot',snap,jobs,hot,conf,method)
                        if n==12 and bw==1:
                            for method in ('D-whole','D-JIT'):
                                save_run(rows,'snapshot',snap,jobs,hot,conf,method)
                            for method in ('D','E'):
                                for batch,mode in ((1,'soft'),(4,'force'),(16,'force'),(0,'force')):
                                    save_run(rows,'snapshot',snap,jobs,hot,conf,method,batch,mode)
                        if n==12 and bw==1 and tier=='critical':
                            mc=minimum_capacity(jobs,d);mt=maximum_page_time(jobs,m)
                            fr=dict(pack=pack,turn=j,capacity=m,page_us=d,
                                    min_capacity=mc,max_page_us=str(mt),capacity_floor=capacity_floor(jobs))
                            for label,size in [('minus',mc-1 if mc else None),('at',mc),('plus',mc+1 if mc else None)]:
                                fr['M_'+label]=('none' if size is None else 'illegal_initial' if size<capacity_floor(jobs) else int(feasible(jobs,size,d)))
                            for label,f in [('slower',Fraction(101,100)),('at',1),('faster',Fraction(99,100))]:
                                fr['B_'+label]=int(feasible(jobs,m,mt*f)) if mt is not None and mt!=inf else ''
                            front.append(fr)
                    if n==12 and bw==1:
                        for f in (.5,2):
                            altered=shape(sessions[:n],u,f)
                            for method in ('D','E'):
                                save_run(rows,'closed',altered,None,None,dict(base,u_factor=f),method,mode='soft')
            print(pack,n,len(rows),flush=True)
        for rank,seq in enumerate(shape(sessions,u)):
            for j,t in enumerate(seq):
                errors.append(dict(pack=pack,rank=rank,turn=j+1,estimated_us=t.estimate,
                                   observed_proxy_us=t.use,error_us=t.estimate-t.use))
        write_csv(output,rows)
        write_csv('results/real_frontiers.csv',front)
        write_csv('results/u_errors.csv',errors)
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--page-us',type=int)
    parser.add_argument('--output',default='results/e2.csv')
    args=parser.parse_args()
    baseline=args.page_us or json.loads(Path('results/hicache_calibration.json').read_text())['baseline_page_us']
    run(baseline,args.output)
