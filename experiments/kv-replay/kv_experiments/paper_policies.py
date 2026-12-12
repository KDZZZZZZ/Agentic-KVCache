"""Published rules mapped to private prefixes, one read lane and a write-through L3."""
from collections import deque
from dataclasses import dataclass
from math import ceil,exp,inf

PAPERS=('EDD','Nalar','CacheWise','RR-Evict','Continuum','TokenCake','TripleKV-Oracle','MIA-style')
# Fixed before comparisons; all times in microseconds.
TAU=1_000_000
BETA=1.0
EPS=1.0
TTL=120_000_000


def gate(name,n,r,w,d,q=0):
    if name in ('EDD','MIA-style'): return 0
    if name=='Continuum': return w   # TTL protection, demand recovery
    if name=='TokenCake':return max(0,w-(n-r)*d*2)
    lead=d if name=='TripleKV-Oracle' else 0
    return max(0,w+q-(n-r)*d-lead)


def layout(name,jobs,capacity,d):
    from policies import Decision
    mean=sum(j[0] for j in jobs)/max(1,len(jobs))
    holds=tuple(r if name=='Continuum' and r*d > r*w/mean else 0 for n,r,w,u in jobs)
    delays=tuple(gate(name,n,r,w,d) for n,r,w,u in jobs)
    return Decision(tuple(sorted(range(len(jobs)),key=lambda i:(jobs[i][2],i))),holds,delays)


def mia_loss(w,missing,d,q=0,c=0,tau=TAU):
    return exp(-w/tau)*max(0,max(w,q)+d*missing-max(w,c))


def drop_in_order(victims,available,count):
    result={}
    for v in victims:
        take=min(count,available[v])
        if take:
            result[v]=take;count-=take
        if count==0:break
    return result


class TripleQueues:
    """Miss/prefetch/store FIFO, inclusive L1 watches and three L2 classes."""
    def __init__(self,ttl=TTL):
        self.ttl=ttl;self.classes={};self.watch={};self.tasks=[deque(),deque(),deque()]
    def claim(self,key,now,l1=False,l2=False):
        if l1 and not l2:self.watch[key]=now+self.ttl
        if l2:self.classes[key]=(1 if l1 else 2,now,now+self.ttl)
        if not l1 and not l2:self.enqueue(1,key)
    def l1_evict(self,key,now):
        until=self.watch.pop(key,0)
        if until>now:self.enqueue(1,key)
        if self.classes.get(key,(0,))[0]==1:self.classes[key]=(2,now,self.classes[key][2])
    def consume(self,key,now):
        self.watch.pop(key,None);self.classes[key]=(0,now,0)
    def rank(self,key,now,stamp):
        rank,when,expiry=self.classes.get(key,(0,stamp,0))
        return (rank,when) if expiry>now else (0,expiry if rank else when)
    def enqueue(self,kind,key):
        if kind==0 and key in self.tasks[1]:self.tasks[1].remove(key)
        if key not in self.tasks[kind]:self.tasks[kind].append(key)
    def pop(self,write_lane=False):
        for rank in ((2,0,1) if write_lane else (0,1,2)):
            if self.tasks[rank]:return rank,self.tasks[rank].popleft()
        return None


class PaperState:
    def __init__(self,name,count,delta,params=None,paired=False):
        self.name=name;self.d=delta;self.cursor=0
        self.paired=paired
        self.params=params or {}
        self.tau=self.params.get('tau_us',TAU);self.beta=self.params.get('beta',BETA)
        self.triple=TripleQueues(self.params.get('protection_ttl_us',TTL) if paired else TTL)
        self.protected_until=[-1]*count
        self.admitted={};self.rr_chunk=self.params.get('rr_chunk',1);self.dispatching=None
    def end_turn(self,i,now):
        self.triple.consume(i,now);self.admitted.pop(i,None);self.protected_until[i]=-1
    def observe(self,pending,n,hot,due,now,gates):
        for i in pending:
            rel=max(0,due[i]-now)
            at=now+gate(self.name,n[i],hot[i],rel,self.d)
            if self.name=='TripleKV-Oracle':
                at=now+max(0,rel-(n[i]-hot[i])*self.d-self.params.get('lead_pages',1)*self.d)
            if self.name=='TokenCake':
                at=now+max(0,rel-(n[i]-hot[i])*self.d*self.params.get('upload_lead',2))
            # A once-issued hint remains live for this suspension.
            if i in self.admitted:at=now
            gates[i]=at
            if self.name=='TripleKV-Oracle' and at<=now and i not in self.admitted:
                self.triple.claim(i,now,l2=hot[i]>0);self.admitted[i]=now
                if not hot[i]:self.triple.enqueue(1,i)
    def read_started(self,i,now,due):
        self.admitted.setdefault(i,now)
        if self.name=='TripleKV-Oracle':
            self.triple.watch.pop(i,None)
        if self.name=='MIA-style':self.protected_until[i]=due
    def read_done(self,i,now):
        if self.name=='TripleKV-Oracle':
            start=self.admitted.get(i,now)
            # Queue recency is its insertion time. A later completion does not
            # extend the timeout originally attached to the prefetch request.
            entered=now if self.paired else start
            self.triple.classes[i]=(2,entered,start+self.triple.ttl)

    def next_expiry(self, pending, now):
        if self.name != 'TripleKV-Oracle':
            return inf
        return min((self.triple.classes[i][2] for i in pending
                    if i in self.triple.classes and self.triple.classes[i][2]>now),
                   default=inf)
    def select(self,eligible,due,gate_times,now):
        if self.name=='TripleKV-Oracle':
            # Promote queued speculative work at demand, preserving FIFO per lane.
            live=set(eligible)
            for q in self.triple.tasks[:2]:
                for key in list(q):
                    if key not in live:q.remove(key)
            for i in sorted(eligible,key=lambda j:(min(due[j],gate_times[j]),j)):
                self.triple.enqueue(0 if due[i]<=now else 1,i)
            # A submission enqueues all its prefix blocks together. Keep FIFO
            # ownership across those blocks, promoting any arrived demand first.
            active=self.dispatching
            if active in live and (due[active]<=now or not self.triple.tasks[0]):
                return active
            picked=self.triple.pop()
            self.dispatching=picked[1] if picked else eligible[0]
            return self.dispatching
        return min(eligible,key=lambda i:(due[i]>now,due[i],i))
    def reserve(self,need,free,other_critical,batch,demand):
        if self.name!='TokenCake' or demand:return min(batch or need,need)
        # Identical agent importance, shared free pool; protect actual due deficits.
        budget=max(0,free-max(0,other_critical))
        return min(need,ceil(need/2),budget, batch if batch else need)

    def evictions(self,i,need,candidates,n,hot,protect,due,now,touched,reads=1):
        available={v:hot[v]-protect[v] for v in candidates}
        lru=sorted(candidates,key=lambda v:(touched[v],v))
        due_now=due[i]<=now
        if self.name=='RR-Evict':
            drops={};count=len(n)
            remaining=need
            while remaining:
                choices=[v for v in candidates if drops.get(v,0)<available[v]]
                if not choices:break
                v=min(choices,key=lambda x:(x-self.cursor)%count)
                take=min(remaining,self.rr_chunk,available[v]-drops.get(v,0))
                drops[v]=drops.get(v,0)+take;remaining-=take;self.cursor=(v+1)%count
            return drops,True
        if self.name=='Nalar':
            far=sorted(candidates,key=lambda v:(-due[v],v))
            willing=[v for v in far if due[v]-now>n[v]*self.d]
            if due_now:willing += [v for v in lru if v not in willing]
            return drop_in_order(willing,available,need),True
        if self.name=='CacheWise':
            lru=sorted(candidates,key=lambda v:(-due[v],touched[v],v))
        if self.name=='TripleKV-Oracle':
            lru=sorted(candidates,key=lambda v:(self.triple.rank(v,now,touched[v]),v))
            if not due_now:lru=[v for v in lru if self.triple.rank(v,now,touched[v])[0]==0]
        if self.name!='MIA-style':return drop_in_order(lru,available,need),True
        return self.mia(i,need,lru,available,n,hot,due,now,reads)

    def mia(self,i,need,lru,available,n,hot,due,now,reads):
        """Score physical suffix sets against the default LRU set using point timing."""
        d=self.d; w=[max(0,t-now) for t in due]
        weights={v:exp(-w[v]/self.tau)*d for v in lru}
        reference=drop_in_order(lru,available,need)
        by_cost=sorted(lru,key=lambda v:(self.protected_until[v]>now,weights[v],v))
        orders=[lru,by_cost,list(reversed(lru))]
        if need:
            orders.extend([[v]+[k for k in by_cost if k!=v] for v in lru if available[v]>=need])
        best=reference;best_score=0
        for order in orders:
            trial=drop_in_order(order,available,need)
            if sum(trial.values())<need:continue
            # At dispatch Q=C=0; in the point model L(V)-L(0) is linear in
            # evicted pages. Evaluate the same deltas without repeated exponentials.
            changes=[(reference.get(v,0)-trial.get(v,0))*weights[v] for v in lru]
            score=sum(changes)-self.beta*sum(max(0,-x) for x in changes)-EPS
            if score>best_score:best_score=score;best=trial
        if w[i]==0:return best,True
        lane=reads*d;miss=n[i]-hot[i]
        demand=mia_loss(w[i],miss,d,tau=self.tau)
        # Prefetch shifts the future resource availability Q and reduces missing bytes.
        early=mia_loss(w[i],max(0,miss-reads),d,q=lane,tau=self.tau)
        harm=sum(weights[v]*k for v,k in best.items())
        lane_harm=sum(max(0,mia_loss(w[v],n[v]-hot[v],d,q=lane,tau=self.tau)-mia_loss(w[v],n[v]-hot[v],d,tau=self.tau)) for v in lru)
        return best,demand-early>(1+self.beta)*(harm+lane_harm)+EPS
