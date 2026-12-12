"""Map paper decisions to cumulative, page-aligned Engine actions and live observations."""
from paper_policies import PAPERS,PaperState,gate

class Adviser:
    def __init__(self,policy,delta):
        self.policy=policy;self.delta=delta
        self.index={};self.rule=PaperState(policy,0,delta);self.gpus={};self.tracked=set()
    def key(self,sid):
        if sid not in self.index:
            self.index[sid]=len(self.index);self.rule.protected_until.append(-1)
        return self.index[sid]
    def remove(self,sid,now):
        if sid not in self.index:return
        self.rule.end_turn(self.index[sid],now)
        self.gpus.pop(sid,None)
        watched=[k for k in self.rule.triple.watch if isinstance(k,tuple) and k[0]==sid]
        for k in watched:self.rule.triple.consume(k,now)
        self.tracked.discard(sid)
    def see(self,w,gpu,host,now,page):
        if self.policy!='TripleKV-Oracle':return
        current={k for a,b in gpu for k in range((a+page-1)//page,b//page)}
        local={k for a,b in host for k in range((a+page-1)//page,b//page)}
        old=self.gpus.get(w.sid,set())
        missing=len(w.ids)//page-len(current|local)
        if w.sid not in self.tracked and w.due-now<=max(0,missing)*self.delta+self.delta:
            self.tracked.add(w.sid)
            for k in current:self.rule.triple.claim((w.sid,k),now,l1=True,l2=k in local)
        for k in old-current:
            key=(w.sid,k)
            if self.rule.triple.watch.get(key,-1)>now:
                self.rule.triple.l1_evict(key,now)
                # It becomes a regular native cumulative-prefix read at the next tick.
                self.rule.admitted[self.key(w.sid)]=now
        self.gpus[w.sid]=current

    def advise(self,seen,jobs,free,now,batch):
        ids=[self.key(w.sid) for w,g,h in seen];N=len(self.index)
        n=[0]*N;hot=[0]*N;due=[0]*N;touched=list(range(N));gates=[0]*N;zero=[0]*N
        for k,(w,g,h),(nn,rr,wr,u) in zip(ids,seen,jobs):
            n[k]=nn;hot[k]=rr;due[k]=w.due;touched[k]=w.due-wr
        self.rule.observe(ids,n,hot,due,now,gates)
        eligible=[k for k in ids if n[k]>hot[k] and gates[k]<=now]
        if self.policy=='MIA-style':eligible=[k for k in eligible if due[k]>now]
        target=None;end=0;drops={};pri={k:0 for k in ids}
        while eligible:
            i=self.rule.select(eligible,due,gates,now);eligible.remove(i)
            need=n[i]-hot[i]
            critical=sum(n[k]-hot[k] for k in ids if k!=i and due[k]<=now)
            read=self.rule.reserve(need,free,critical,batch,due[i]<=now)
            if read==0:continue
            victims=[v for v in ids if v!=i and hot[v]]
            dx,ok=self.rule.evictions(i,max(0,read-free),victims,n,hot,zero,due,now,touched,read)
            if ok and free+sum(dx.values())>=read:
                target=i;end=hot[i]+read;drops=dx;break
        mean=sum(n[k] for k in ids)/len(ids)
        for k in ids:
            if self.policy=='Continuum':
                if hot[k]*self.delta>hot[k]*max(0,due[k]-now)/mean:pri[k]=10
            elif self.policy=='TripleKV-Oracle':
                if jobs[ids.index(k)][2]<=max(0,n[k]-hot[k])*self.delta+self.delta or k in self.rule.admitted:
                    pri[k]=20
            elif target is not None and drops and hot[k]>drops.get(k,0):pri[k]=10
        desired=[(hot[k]-drops.get(k,0) if pri[k] else 0,pri[k]) for k in ids]
        return desired,(ids.index(target),end) if target is not None else None
