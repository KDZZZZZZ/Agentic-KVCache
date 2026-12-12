"""Regression, paired-input and invariance checks for the complete CPU deliverables."""
import argparse
import ast
import collections
import csv
import gzip
import hashlib
import heapq
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from benchmark import replay
from page import fixed,solve,_at_k,order_steps
from paper_policies import PaperState,TripleQueues,mia_loss,layout
from simulator import simulate,Turn
from e1 import write_csv
from traces import PACKS,sha,lcp


def verify_leaf(source):
    # Run the exact patched upstream function with a minimal allocator fixture.
    s=(source/'python/sglang/srt/mem_cache/unified_cache/control_protection.py').read_text()
    fn=next(n for n in ast.parse(s).body if getattr(n,'name',None)=='evict_by_host_priority')
    ns={'heapq':heapq,'envs':SimpleNamespace(SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=SimpleNamespace(get=lambda:False))}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<upstream control_protection>','exec'),ns)
    outcomes=[]
    for writeback in (False,True):
        class Node:
            def __init__(self,s):self.id=s;self.component_data={'full':SimpleNamespace(host_value=[s])};self.parent=None
        a,b=Node(1),Node(2);ev=[];dups=[]
        tree=SimpleNamespace(is_write_back=writeback,control_state=SimpleNamespace(host_priorities={2:2}),
                evictable_host_leaves={a,b},full_host_duplicates={},
                _reclaim_full_host_duplicates=lambda *args,**kw:dups.append(1))
        def remove(x,tracker,*_,**kw):ev.append(x.id);tree.evictable_host_leaves.remove(x);tracker['full']+=1
        tree._evict_host_leaf=remove
        comp=SimpleNamespace(tree_core=tree,component_type='full',session_ref_eviction_strategy=lambda x:x.id)
        ns['evict_by_host_priority'](comp,1,{'full':0},[],[],[])
        assert ev==[1] and bool(dups)==writeback
        outcomes.append(dict(write_back=writeback,evicted=ev,duplicate_reclaim=bool(dups)))
    return outcomes


def verify(source=None):
    frozen=json.loads(Path('frozen/manifest.json').read_text());members=set();covered=0
    for k in PACKS:
        path=Path('frozen')/(k+'.json.gz')
        assert sha(path)==frozen['file_hashes'][path.name]
        sessions=json.loads(gzip.decompress(path.read_bytes()))
        for s in sessions:
            assert s['sid'] not in members;members.add(s['sid'])
            for a,b in zip(s['turns'],s['turns'][1:]):
                assert lcp(a['ids'],b['ids'])==b['prior_input_lcp']
                assert len(a['ids'])//64==b['prior_input_lcp']//64
                covered+=1
    rows=[]
    branches = {'zero_return': 0, 'positive_search': 0, 'positive_search_optimal': 0}
    for r in csv.DictReader(open('results/e1.csv')):
        j=json.loads(r['jobs']);m=int(r['capacity']);d=int(r['page_ms'])
        by_return = sorted(range(len(j)), key=lambda i: j[i][2])
        first = fixed(j, m, by_return, d)
        optimum = int(r['optimal_ms'])
        with patch('page.order_steps', wraps=order_steps) as search:
            p = solve(j, m, d)
        if first.cost == 0:
            assert not search.called and p == first and optimum == 0
            branches['zero_return'] += 1
        else:
            assert search.call_count == 1 and optimum > 0
            assert p == fixed(j, m, p.order, d)
            branches['positive_search'] += 1
        v=simulate([[Turn(n,w,u,u)] for n,_,w,u in j],m,d,'E',initial=[r for n,r,w,u in j])
        assert v['J_us']==replay(j,m,p.order,p.keep,d)==int(r['free_ms'])
        if first.cost > 0 and v['J_us'] == optimum:
            branches['positive_search_optimal'] += 1
        order=json.loads(r['order']);p=fixed(j,m,order,d)
        lo=_at_k(j,m,order,d,p.U,p.L,p.U)
        rows.append(dict(case=r['case'],L=p.L,U=p.U,selected=p.K,one_candidate_ms=lo.cost,exact_ms=p.cost))
    write_csv('results/retention_ablation.csv',rows)
    fixture=[(4,0,4,4),(4,0,8,1),(10,10,16,1)]
    ss=[[Turn(n,w,u,u)] for n,r,w,u in fixture]
    costs=[simulate(ss,10,1,'D',batch=k,initial=[0,0,10])['J_us'] for k in (1,0)]
    assert costs==[0,1]
    queues=TripleQueues(ttl=10);queues.claim('g',0,l1=True);queues.claim('b',0,l1=True,l2=True)
    queues.claim('p',0,l2=True);assert queues.rank('g',0,0)<queues.rank('b',0,0)<queues.rank('p',0,0)
    queues.l1_evict('b',2);assert queues.rank('b',3,0)[0]==2
    queues.l1_evict('g',3);queues.enqueue(0,'g');queues.enqueue(2,'store')
    assert queues.pop()==(0,'g') and queues.pop(write_lane=True)==(2,'store')
    assert queues.rank('p',10,0)[0]==0
    rr=PaperState('RR-Evict',4,1)
    dx,_=rr.evictions(3,60,[0,1,2],[100]*4,[100]*4,[0]*4,[8]*4,0,[0]*4)
    assert dx=={0:20,1:20,2:20}
    assert PaperState('TokenCake',3,1).reserve(50,12,6,64,False)==6
    assert PaperState('TokenCake',3,1).reserve(9,40,0,16,False)==5
    assert abs(mia_loss(0,4,2,3,1)-10)<1e-9
    assert layout('Nalar',[(8,3,100,0)],8,3).delay==(85,)
    # All colliding, competing due requests eventually restore without FIFO churn.
    stalled=[[Turn(4,6000,6000,6000)],[Turn(4,6000,3000,3000)]]
    assert simulate(stalled,4,2000,'TripleKV-Oracle',initial=[0,4])['recoveries']==2
    result=dict(disjoint_sessions=len(members),checked_transitions=covered,independent_action_replays=len(rows),
                small_instance_solver_branches=branches,
                zero_example_page_whole=costs,paper_mechanism_tests='passed')
    if source:result['pinned_engine_leaf_fixture']=verify_leaf(source)
    Path('results/verification.json').write_text(json.dumps(result,indent=2));print(result)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--engine',type=Path)
    verify(p.parse_args().engine)
