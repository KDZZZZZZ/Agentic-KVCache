"""CPU-only independent verification and regression tests. No dependencies."""
import json
import random
from pathlib import Path
from page import fixed,exact,solve,replay,lower_bound
from oracle import oracle
from page import _candidates, _next, _indices, _batch_bound

def cost(jobs,M,d=1):
    p=solve(jobs,M,d)
    return replay(jobs,M,p.order,p.keep,d)[0]

def regressions():
    jobs=[(1,0,12,8),(1,0,22,4),(2,0,23,4)]
    p=solve(jobs,3,2)
    assert p.cost==0 and replay(jobs,3,p.order,p.keep,2)[2]==(2,4,22)
    jobs=[(1,0,0,1),(1,0,0,0),(1,1,11,0)]
    p=fixed(jobs,2,[0,1,2],5)
    assert (p.U,p.K,p.starts,p.cost)==(0,1,(5,11,11),16)
    assert p.cost==oracle(jobs,2,[0,1,2],5)
    jobs=[(4,0,4,10),(4,0,5,1),(10,10,22,1)]
    p=solve(jobs,10)
    assert p.keep==(0,0,2) and p.cost==3
    assert cost([],1)==0 and cost([(1,0,1,0)],1)==0
    for m in (3,4,10,32,100):
        # No constant ratio, although zero is never missed.
        jobs=[(1,0,1,6),(1,0,2,1)]+[(1,0,10+2*k,1) for k in range(m)]
        assert cost(jobs,1)==m+3
        assert fixed(jobs,1,range(m+2)).cost==6
        # Adversarial to a score that counts only individual contenders.
        jobs=[(m-1,0,m-1,m*(m+1))]+[(1,0,m,m)]*m
        assert cost(jobs,m)==2*m
    huge=10**12
    assert cost([(huge,0,0,1),(huge,0,0,1)],huge)==3*huge+1

def test(N=5000, seed=461338):
    regressions()
    g=random.Random(seed)
    hits=zero=checked=chosen_hi=aligned=0
    for k in range(N):
        m=g.randint(1,5)
        count=g.randint(1,4)
        d=g.randint(1,4)
        a=[]
        left=m
        for i in range(count):
            n=g.randint(1,m)
            r=g.randint(0,min(n,left))
            left-=r
            a.append((n,r,g.randint(0,6*d),g.randint(0,6*d)))
        g.shuffle(a)
        pi=g.sample(range(count),count)
        x=oracle(a,m,pi,d)
        p=fixed(a,m,pi,d)
        assert x==p.cost,(a,m,d,pi,x,p)
        assert sum(0<v<j[1] for j,v in zip(a,p.keep))<=1
        if all(w%d==u%d==0 for n,r,w,u in a):
            assert p.K==p.U
            aligned+=1
        chosen_hi+=p.K>p.U
        opt=oracle(a,m,None,d)
        if k<1000:
            assert opt==exact(a,m,d).cost,(a,m,d,opt,exact(a,m,d))
            checked+=1
        b=solve(a,m,d)
        value=replay(a,m,b.order,b.keep,d)[0]
        assert lower_bound(a,m,d)<=opt<=value<=b.cost,(a,m,d,opt,b,value)
        if opt==0:
            assert value==0
            zero+=1
        hits+=value==opt
        # Given a prefix of pi, both projected suffix sums must be no
        # higher than the cost of the particular extension pi.
        state=(0,0,0,[])
        pending=[True]*count
        idx=_indices(a,d)
        paid=0
        for i in pi:
            steps=list(_candidates(a,pending,idx[1],m,d,state))
            single=sum(t for _,t,_,_ in steps)
            batch=_batch_bound(a,pending,m,d,state,idx)
            assert paid+max(single,batch)<=x+sum(j[2] for j in a)
            u=next(t for j,t,_,_ in steps if j==i)
            paid+=u
            pending[i]=False
            state=_next(a,state,i,u)
    for _ in range(200):
        m=g.randint(1,4)
        d=g.randint(1,4)
        left=m
        u=g.randint(0,6)
        jobs=[]
        for i in range(g.randint(1,4)):
            r=g.randint(0,left)
            left-=r
            jobs.append((m,r,g.randint(0,20),u))
        g.shuffle(jobs)
        assert cost(jobs,m,d)==oracle(jobs,m,None,d)
    return dict(seed=seed,instances=N,random_fixed_orders_matching_oracle=N,
                equal_use_full_capacity_regressions=200,
                checked_free_order_by_permutations=checked,aligned=aligned,
                chosen_upper_adjacent_candidate=chosen_hi,free_order_exact_hits=hits,
                free_order_zero_hits=zero,free_order_zero_misses=0,
                valid_global_bounds=N,regressions='passed')

if __name__=='__main__':
    result=json.dumps(test(),indent=2)
    Path('validation.json').write_text(result+'\n')
    print(result)
