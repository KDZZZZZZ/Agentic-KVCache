"""Independent KV pages, one streaming read lane. Python 3.10+.
Input: list of (pages, hot_prefix, tool_time, use_duration), capacity M, delta.
Use integers in a common time unit or Fraction for exact arithmetic.
All job indices are zero based. No per-page loop in the scheduler.
"""
from __future__ import annotations
from dataclasses import dataclass
from heapq import heappop, heappush
from bisect import insort
from fractions import Fraction
from itertools import permutations
from math import inf

@dataclass(frozen=True)
class Plan:
    order: tuple    # proposed use order (all jobs)
    keep: tuple     # in input order
    starts: tuple   # ordered use times, in input order
    cost: object    # sum of starts - tool times
    L: int          # bandwidth lower endpoint
    U: int          # capacity upper endpoint
    @property
    def K(self):
        return sum(self.keep)

def _check(jobs, M, d):
    if type(M) is not int or M <= 0 or not isinstance(d, (int, Fraction)) or d <= 0:
        raise ValueError('positive integer capacity and positive exact page time required')
    for n, r, w, u in jobs:
        if not (type(n) is type(r) is int and 0 <= r <= n <= M and n > 0 and
                isinstance(w, (int, Fraction)) and isinstance(u, (int, Fraction)) and min(w,u) >= 0):
            raise ValueError('expected (positive pages, hot prefix, exact tool time, exact use time)')
    if sum(j[1] for j in jobs) > M:
        raise ValueError('initial pool overfull')

class _Slots:
    """Stream of reusable slots. First M virtual positions are free at time zero.
    h(z) considers capacity only. The lane work term is accounted for separately.
    Call by_rank or by_time monotonically, inserting new releases after each query.
    """
    def __init__(self, M, d):
        self.z, self.t, self.d, self.heap = M, 0, d, []
    def add(self,f,n):
        heappush(self.heap,(f,n))
    def _take(self,x):
        f,c = heappop(self.heap)
        self.t = max(self.t,f) + x*self.d
        self.z += x
        if x < c:
            self.add(f,c-x)
    def by_rank(self,z):
        while self.z < z:
            if not self.heap:
                return inf
            self._take(min(z-self.z,self.heap[0][1]))
        return self.t
    def by_time(self,t):
        while self.heap:
            f,c = self.heap[0]
            x = min(c,(t-max(self.t,f))//self.d)
            if x <= 0:
                break
            self._take(x)
        return self.z

def _plan(jobs,order,a,K,L,U):
    keep = [0]*len(jobs)
    for i in order:
        keep[i] = min(K,jobs[i][1])
        K -= keep[i]
    assert K == 0
    return Plan(order,tuple(keep),tuple(a),sum(a)-sum(x[2] for x in jobs),L,U)

def _at_k(jobs,M,order,d,K,L,U):
    rank = _Slots(M,d)
    P = R = last = 0
    a = [0]*len(order)
    for i in order:
        n,r,w,u = jobs[i]
        P += n
        R += r
        z = P + max(0,K-R)
        a[i] = last = max(last,w,(z-K)*d,rank.by_rank(z))
        if last == inf:
            return None
        rank.add(last+u,n)
    return _plan(jobs,order,a,K,L,U)

def fixed(jobs, M, order, delta=1):
    """Exact minimum for nondecreasing use starts in 'order', allowing ties.
    O(N log N) operations, O(N) space, arbitrary integer or rational times.
    """
    order = tuple(order)
    _check(jobs,M,delta)
    if sorted(order) != list(range(len(jobs))):
        raise ValueError('expected permutation')
    U = sum(x[1] for x in jobs)
    rank, time = _Slots(M,delta), _Slots(M,delta)
    P = R = last = L = 0
    a = [0]*len(jobs)
    for i in order:
        n,r,w,u = jobs[i]
        P += n
        R += r
        a[i] = last = max(last, w, (P-R)*delta, rank.by_rank(P))
        L = max(L,P-last//delta)
        U = min(U,R + time.by_time(last) - P)
        rank.add(last+u,n)
        time.add(last+u,n)
    # The relaxed start times are attainable exactly when the integer
    # interval [L,U] is nonempty. Prefer its right end to avoid extra reads.
    if L <= U:
        return _plan(jobs,order,a,U,L,U)
    # At most one page separates the bandwidth and capacity constraints.
    assert L == U+1
    lo = _at_k(jobs,M,order,delta,U,L,U)
    hi = _at_k(jobs,M,order,delta,L,L,U)
    assert lo is not None
    return hi if hi is not None and hi.cost <= lo.cost else lo

def replay(jobs,M,order,keep,delta=1):
    """Execute retained prefixes and stream missing suffixes ASAP in order.
    Automatic use may move a job ahead of its proposed order. Returns
    (sum of extra waits, starts in input order, read finishes in input order).
    """
    _check(jobs,M,delta)
    if len(keep)!=len(jobs) or sorted(order)!=list(range(len(jobs))):
        raise ValueError('bad plan')
    slots = _Slots(0,delta)
    free = M - sum(keep)
    if free:
        slots.add(0,free)
    a = [0]*len(jobs)
    done = [0]*len(jobs)
    for i,(n,r,w,u) in enumerate(jobs):
        if not (type(keep[i]) is int and 0<=keep[i]<=r):
            raise ValueError('invalid prefix')
        if n == keep[i]:
            a[i] = w
            slots.add(w+u,n)
    for i in order:
        n,r,w,u = jobs[i]
        miss = n-keep[i]
        if miss:
            done[i] = slots.by_rank(slots.z+miss)
            if done[i]==inf:
                raise ValueError('plan deadlocks')
            a[i] = max(w,done[i])
            slots.add(a[i]+u,n)
    return sum(a)-sum(x[2] for x in jobs),tuple(a),tuple(done)

def exact(jobs,M,delta=1):
    """Exponential reference, small N only. Never called by solve()."""
    return min((fixed(jobs,M,p,delta) for p in permutations(range(len(jobs)))),key=lambda x:x.cost)

def _candidates(jobs, pending, by_size, M, d, state):
    """Merge monotone rank demands with compressed releases in one pass."""
    P,R,t,events = state
    z,h,b = M,0,0
    for i in by_size:
        if not pending[i]:
            continue
        n,r,w,u = jobs[i]
        target = P+n
        while b < len(events) and z+events[b][1] <= target:
            f,c = events[b]
            h = max(h,f) + d*c
            z += c
            b += 1
        cap = h
        if target > z:
            cap = max(h,events[b][0]) + (target-z)*d
        lane = (target - R - r)*d
        yield i,max(t,w,lane,cap),lane,cap

def _next(jobs,state,i,a):
    P,R,t,events = state
    n,r,w,u = jobs[i]
    new = events.copy()
    insort(new,(a+u,n))
    return P+n,R+r,a,new

def _indices(jobs,d):
    ids = range(len(jobs))
    e = [max(w,(n-r)*d) for n,r,w,u in jobs]
    return (e, sorted(ids,key=lambda i:jobs[i][0]),
            sorted(ids,key=lambda i:jobs[i][0]-jobs[i][1]),
            sorted(ids,key=e.__getitem__), sorted(ids,key=lambda i:jobs[i][3]),
            sorted(ids,key=lambda i:e[i]+jobs[i][3]))

def _batch_bound(jobs,pending,M,d,state,indices):
    """Optimistic rank-by-rank suffix. Every assigned time is a lower bound.
    Use smallest sizes for demand, largest for release supply. No future
    request can free a slot before a corresponding virtual release.
    """
    P,R,t,events = state
    e,sizes,miss,solo,uses,ends = indices
    def active(x):
        return [i for i in x if pending[i]]
    s,q,es,us,fs = map(active,(sizes,miss,solo,uses,ends))
    budget = P-R
    total = 0
    z,h = M,0
    k = l = 0
    future = []
    for j,i in enumerate(s):
        P += jobs[i][0]
        budget += jobs[q[j]][0]-jobs[q[j]][1]
        while z < P:
            if k < len(events) and (l == len(future) or events[k][0] <= future[l][0]):
                f,count = events[k]
                k += 1
            else:
                f,count = future[l]
                l += 1
            z += count
            h = max(h,f)+count*d
        # h refers to the end of the last block, which may overshoot P.
        cap = max(0,h-(z-P)*d)
        b = max(t,e[es[j]],budget*d,cap)
        total += b
        if j==0:
            first = b
        release = max(b+jobs[us[0]][3], first+jobs[us[j]][3], e[fs[j]]+jobs[fs[j]][3])
        future.append((release,jobs[s[-1-j]][0]))
    return total

def solve(jobs,M,delta=1):
    """Free order heuristic. Exactly optimize retention for the selected order."""
    _check(jobs,M,delta)
    N = len(jobs)
    by_w = sorted(range(N),key=lambda i:jobs[i][2])
    zero = fixed(jobs,M,by_w,delta)
    if zero.cost == 0:
        return zero
    return fixed(jobs,M,tuple(order_steps(jobs,M,delta)),delta)

def order_steps(jobs,M,delta=1):
    """Generate the nonzero-path candidate order, one greedy decision per step."""
    N = len(jobs)
    pending = [True]*N
    indices = _indices(jobs,delta)
    by_size = indices[1]
    state = 0,0,0,[]
    for _ in range(N):
        rows = list(_candidates(jobs,pending,by_size,M,delta,state))
        def ready(row):
            i,t,lane,cap = row
            n,r,w,u = jobs[i]
            return t,t+u,max(lane,cap),w,n,i
        def release(row):
            return (row[1]+jobs[row[0]][3],)+ready(row)
        A,B = min(rows,key=ready), min(rows,key=release)
        best = None
        for row in ([A] if A==B else [A,B]):
            i,a,_,_ = row
            after = _next(jobs,state,i,a)
            pending[i] = False
            single = sum(v for j,v,_,_ in _candidates(jobs,pending,by_size,M,delta,after))
            batch = _batch_bound(jobs,pending,M,delta,after,indices)
            # Both bounds apply to the same suffix. Never add them.
            total = a + max(single,batch)
            pending[i] = True
            score = total,ready(row)
            if best is None or score < best[0]:
                best = score,i,after
        _,i,state = best
        pending[i] = False
        yield i

def lower_bound(jobs,M,delta=1):
    """A valid lower bound on free-order total extra wait; O(N log N)."""
    _check(jobs,M,delta)
    return (_batch_bound(jobs,[True]*len(jobs),M,delta,(0,0,0,[]),_indices(jobs,delta))
            - sum(w for n,r,w,u in jobs))
