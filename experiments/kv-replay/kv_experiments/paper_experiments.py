"""Paired CPU comparisons, legal resource frontiers and calibration-only model selection."""
import argparse
import csv
import json
import math
import statistics
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns
from e1 import write_csv
from e2 import calibrate,load,shape,one_snapshot
from frontier import minimum_capacity,maximum_page_time,capacity_floor
from page import fixed
from paper_policies import PAPERS
from simulator import simulate,Turn

MAIN=['A','EDD','SPT','MDD','Nalar','Continuum','CacheWise','RR-Evict','TokenCake','TripleKV-Oracle','MIA-style','D','E']
SSD=['A','Nalar','CacheWise','RR-Evict','TripleKV-Oracle','MIA-style','TokenCake','Continuum','D','E']


def zero_edf(jobs,m,d):
    """Cold, single-use private pages in known aligned windows. Return feasibility alone."""
    import heapq
    if max(n for n,_,_,_ in jobs)>m:return False
    if any(r for _,r,_,_ in jobs):raise ValueError('common-domain test is all-cold')
    left=m;time=0;rel=[]
    for n,_,w,u in sorted(jobs,key=lambda j:j[2]):
        for _ in range(n):
            while rel and rel[0][0]<=time:left+=heapq.heappop(rel)[1]
            if not left:
                if not rel:return False
                t,k=heapq.heappop(rel);time=max(time,t);left+=k
            left-=1;time+=d
            if time>w:return False
        heapq.heappush(rel,(w+u,n))
    return True


def classic():
    rows=[];cache={}
    for data in csv.DictReader(open('results/e1.csv')):
        d=int(data['page_ms']);m=int(data['capacity'])
        j=[(n,0,((w+d-1)//d)*d,((u+d-1)//d)*d) for n,r,w,u in json.loads(data['jobs'])]
        start=perf_counter_ns(); ok=zero_edf(j,m,d);time=(perf_counter_ns()-start)/1e3
        f=fixed(j,m,sorted(range(len(j)),key=lambda i:j[i][2]),d)
        assert ok==(f.cost==0)
        lo=capacity_floor(j);hi=sum(x[0] for x in j)
        mc=next((n for n in range(lo,hi+1) if zero_edf(j,n,d)),None)
        assert mc==minimum_capacity(j,d)
        mt=maximum_page_time(j,m)
        # Independent discrete event times; exhaust the rational candidates
        # with denominators up to the total number of page reads.
        limit=max(w for n,r,w,u in j)
        candidates=sorted({Fraction(v,k) for k in range(1,hi+1) for v in range(1,limit+1)})
        low,high=0,len(candidates)
        while low<high:
            mid=(low+high)//2
            if zero_edf(j,m,candidates[mid]):low=mid+1
            else:high=mid
        exact=candidates[low-1] if low else None
        assert exact==mt
        rows.append(dict(case=data['case'],feasible=ok,min_pages=mc,max_page_ms=str(mt),expanded_us=time))
    write_csv('results/eager_windows.csv',rows)
    timing=[]
    for pages in (16,64,256,1024,4096):
        n=32;j=[(pages,0,(i+1)*pages,pages) for i in range(n)];m=2*pages
        for name,fn in [('EAGER-LFD/common',lambda:zero_edf(j,m,1)),('fixed',lambda:fixed(j,m,range(n),1).cost==0)]:
            samples=[]
            for _ in range(7):
                t=perf_counter_ns();assert fn();samples.append((perf_counter_ns()-t)/1e6)
            timing.append(dict(pages_per_job=pages,N=n,method=name,median_ms=statistics.median(samples)))
    write_csv('results/eager_scaling.csv',timing)


def tiny():
    rows=[]
    for data in csv.DictReader(open('results/e1.csv')):
        d=int(data['page_ms']);m=int(data['capacity']);jobs=json.loads(data['jobs'])
        seqs=[[Turn(n,w*1000,u*1000,u*1000)] for n,r,w,u in jobs]
        for method in MAIN:
            obs=simulate(seqs,m,1000*d,method,initial=[r[1] for r in jobs],mode='force',batch=1)
            v=obs['J_us']/1000;opt=int(data['optimal_ms'])
            lower_ok=v>=opt
            # Dynamic online evictions can change the feasible action set. A
            # smaller cost is reported as a model difference, not a negative gap.
            rows.append(dict(case=data['case'],policy=method,stall_ms=v,static_opt_ms=opt,
                             delta_ms=v-opt,early_evict_pages=obs['evicted_pages'],within_static_opt=lower_ok))
    write_csv('results/paper_tiny.csv',rows)


def run_pack(pack,data,u,caps,d,bs,full):
    rows=[]
    def go(stage,seqs,hot,method,common):
        r=simulate(seqs,common['capacity'],common['page_us'],method,batch=common['batch'],mode='soft',initial=hot)
        r.pop('events')
        return dict(pack=pack,stage=stage,policy=method,**common,**r)
    for count in ((8,12,16,20) if full else (12,)):
        seq=shape(data[:count],u)
        for tier,cap in caps.items():
            for bw in ((0.5,1,2) if full else (1,)):
                for b in bs:
                    base=dict(concurrency=count,tier=tier,capacity=cap,bw=bw,page_us=round(d/bw),batch=b)
                    for policy in MAIN:
                        rows.append(go('closed',seq,None,policy,dict(base,turn=-1)))
                    for j in range(6):
                        snap,_,hot=one_snapshot(seq,j,cap)
                        for policy in MAIN:
                            rows.append(go('snapshot',snap,hot,policy,dict(base,turn=j)))
    return rows


def matrix():
    packs=load();caps,u=calibrate(packs['cal'])
    d=json.loads(Path('results/hicache_calibration.json').read_text())['baseline_page_us']
    primary=run_pack('cal',packs['cal'],u,caps,d,[16],False)
    write_csv('results/paper_calibration.csv',primary)
    scores={p:sum(r['J_us'] for r in primary if r['policy']==p and r['stage']=='closed') for p in ('CacheWise','TokenCake','Continuum')}
    best=min(scores,key=lambda p:(scores[p],p))
    Path('results/paper_selection.json').write_text(json.dumps(dict(rule='min sum of calibration 12-agent closed J across three pre-frozen tiers; alphabetical tie break',scores_us=scores,selected=best),indent=2))
    print('calibration-only selection',scores,best,flush=True)
    for name in ('test1','test2','test3'):
        rows=run_pack(name,packs[name],u,caps,d,[16],True)
        write_csv(f'results/paper_{name}.csv',rows)
        # Page-wise sensitivity on the same clients and absolute budgets.
        write_csv(f'results/paper_page_{name}.csv',run_pack(name,packs[name],u,caps,d,[1],False))
        print(name,len(rows),flush=True)


def secondary():
    """Apply the same published adapters to the frozen independent block-chain trace."""
    with open('results/freeinference_source.json') as source:
        metadata=json.load(source)
    groups={}
    with open('results/freeinference_sessions.csv') as source:
        for row in csv.DictReader(source):
            sessions=groups.setdefault(int(row['pack']),{})
            sequence=sessions.setdefault(row['sid'],[])
            if int(row['turn'])!=len(sequence):
                raise ValueError('nonconsecutive frozen block chain')
            sequence.append(Turn(int(row['prior_blocks']),int(row['gap_us']),
                                 metadata['estimate_us'],int(row['use_proxy_us'])))
    cal=list(groups.pop(0).values())
    typical=statistics.median(sum(s[j].pages for s in cal) for j in range(metadata['depth']))
    rows=[]
    for pack,sessions in groups.items():
        sequences=list(sessions.values())
        for pressure in (.55,.9,1.25):
            cap=round(typical*pressure)
            for delta in (100,500,1000):
                for policy in MAIN:
                    obs=simulate(sequences,cap,delta,policy,batch=16,mode='soft')
                    obs.pop('events')
                    rows.append(dict(pack=pack,concurrency=len(sequences),pressure=pressure,
                                     capacity_blocks=cap,block_us=delta,batch=16,policy=policy,**obs))
        print('secondary',pack,len(rows),flush=True)
    write_csv('results/freeinference_paper.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['matrix','tiny','classic','secondary'])
    globals()[p.parse_args().stage]()
