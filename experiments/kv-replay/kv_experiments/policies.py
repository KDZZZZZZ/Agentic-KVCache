"""Policy decisions use only suspended prefixes and relative times (microseconds)."""
import atexit
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from page import fixed, replay, solve

@dataclass
class Decision:
    order: tuple
    keep: tuple
    delay: tuple
    kinds: tuple = ()
    priorities: tuple = ()
    ttls_us: tuple = ()

_bridge=None
def legacy(jobs,cap,d):
    global _bridge
    if _bridge is None:
        path=os.environ.get('KV_LEGACY_BRIDGE',str(Path(__file__).parent/'legacy/bridge'))
        _bridge=subprocess.Popen([path],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        atexit.register(_bridge.terminate)
    vals=[cap]
    for n,r,w,u in jobs:
        # A pruned branch may need its resident pages back. The PR's transfer
        # prediction is supplied explicitly; one RPC lane and zero lead margin.
        read=max(1, n-r if r==0 else n)
        vals.extend([n,r,(w+999)//1000,(u+999)//1000,(read*d+999)//1000])
    _bridge.stdin.write(' '.join(map(str,vals))+'\n');_bridge.stdin.flush()
    rows=[entry.split(':') for entry in _bridge.stdout.readline().split()]
    if len(rows)!=len(jobs): raise RuntimeError('legacy bridge returned an incomplete plan')
    keep=tuple(int(row[0]) for row in rows)
    delay=tuple(min(j[2],int(row[1])*1000) for j,row in zip(jobs,rows))
    return Decision(tuple(sorted(range(len(jobs)),key=lambda i:(delay[i],jobs[i][2],i))),
                    keep,delay,tuple(row[2] for row in rows),tuple(int(row[3]) for row in rows),
                    tuple(int(row[4])*1000 for row in rows))


def decide(name,jobs,m,d):
    ids=list(range(len(jobs)))
    edd=sorted(ids,key=lambda i:(jobs[i][2],i))
    missing=lambda i: jobs[i][0]-jobs[i][1]
    zeros=(0,)*len(ids)
    from paper_policies import PAPERS,layout
    if name in PAPERS:return layout(name,jobs,m,d)
    if name=='C': return legacy(jobs,m,d)
    if name in ('A','B','EAGER-LFD'):
        when=tuple(w if name=='A' else max(0,w-(n-r)*d) if name=='B' else 0 for n,r,w,u in jobs)
        order=tuple(sorted(edd,key=lambda i:when[i]))
        return Decision(order,zeros,when)
    spt=sorted(ids,key=lambda i:(missing(i),jobs[i][2],i))
    if name in ('Ours','Marginal'):
        cpu = str(Path(__file__).resolve().parents[2] / 'redesign' / 'cpu')
        if cpu not in sys.path:
            sys.path.insert(0, cpu)
        from scheduling_variants import solve_with_prefixes, solve_marginal
        solver = solve_with_prefixes if name == 'Ours' else solve_marginal
        p = solver(jobs, m, d)
    elif name=='E':
        p=solve(jobs,m,d)
    elif name in ('D','D-whole','D-JIT'):
        p=fixed(jobs,m,edd,d)
    elif name=='SPT':
        p=fixed(jobs,m,spt,d)
    elif name in ('MDD','MDD-Base','MDD-Exact','six-rule-adaptation','Greedy-SRPT'):
        remaining=set(ids); clock=0; mdd=[]
        while remaining:
            if name=='Greedy-SRPT':
                ready=[i for i in remaining if jobs[i][2] <= clock]
                i=min(ready or remaining,key=lambda i:(missing(i),jobs[i][2],i))
            else:
                i=min(remaining,key=lambda i:(max(jobs[i][2],clock+missing(i)*d),missing(i),i))
            remaining.remove(i);mdd.append(i);clock+=missing(i)*d
        if name == 'MDD-Base':
            return Decision(tuple(mdd),zeros,zeros)
        p=fixed(jobs,m,mdd,d)
        if name=='six-rule-adaptation':
            orders=[edd,spt,mdd,sorted(ids,key=lambda i:jobs[i][3]),
                    sorted(ids,key=lambda i:max(jobs[i][2],missing(i)*d)+jobs[i][3]),
                    sorted(ids,key=lambda i:jobs[i][2]-missing(i)*d)]
            plans=[fixed(jobs,m,o,d) for o in orders]
            p=min(plans,key=lambda x:replay(jobs,m,x.order,x.keep,d)[0])
    else: raise ValueError(name)
    keep=tuple(k if name!='D-whole' or k==j[1] else 0 for j,k in zip(jobs,p.keep))
    when=tuple(max(0,j[2]-(j[0]-k)*d) if name=='D-JIT' else 0 for j,k in zip(jobs,keep))
    return Decision(p.order,keep,when)
