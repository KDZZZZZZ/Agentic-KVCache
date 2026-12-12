"""Independent event replay; all times integer microseconds, one lane and private prefixes."""
from dataclasses import dataclass
from math import inf
from time import perf_counter_ns
from policies import decide
from paper_policies import PAPERS,PaperState


@dataclass(frozen=True)
class Turn:
    pages: int              # prefix already produced at the preceding completion
    gap: int                # time since preceding completion
    estimate: int           # calibrated before testing
    use: int                # ground truth, visible only to execution


def warm(sizes,capacity):
    """Write through all priming requests in fixed input order; evict oldest suffixes."""
    hot=[0]*len(sizes)
    left=capacity
    for i in reversed(range(len(sizes))):
        hot[i]=min(left,sizes[i]);left-=hot[i]
    return hot


def simulate(traces,capacity,delta,policy,batch=1,mode='force',initial=None,actions=False,driver=None,params=None,profile='archive',
             *, refresh_on_return=None, respect_order=None, trace_plans=False, fit_prefetch=False):
    """Paired controls for uncovered returns and read priority.

    Both default to enabled for Ours in paired soft execution only. Pass False
    to isolate their effects. A refresh_on_return(now, arrivals) callback can
    filter newly due, still missing sessions after in-flight I/O completes.
    respect_order prevents a later read from evicting an earlier pending prefix.
    Ready uses still start immediately. The separate fit_prefetch diagnostic
    allows a short speculative read when a full batch would be refused.
    """
    if delta<=0 or batch<0 or mode not in ('force','soft') or profile not in ('archive','paired'):
        raise ValueError('invalid execution condition')
    paired=profile=='paired'
    default_controls=paired and mode=='soft' and policy=='Ours'
    if refresh_on_return is None: refresh_on_return=default_controls
    if respect_order is None: respect_order=default_controls
    if not isinstance(refresh_on_return,bool) and not callable(refresh_on_return):
        raise ValueError('refresh_on_return must be a bool or a callback')
    if (refresh_on_return or respect_order or fit_prefetch) and (
            not paired or mode!='soft' or policy not in ('Ours','Marginal','MDD-Exact','E')):
        raise ValueError('Planner controls require paired soft execution with an ordered planner')
    replay_start=perf_counter_ns() if paired else None
    ids=range(len(traces))
    turn=[0]*len(traces); n=[seq[0].pages for seq in traces]
    if any(t.pages>capacity or t.pages<=0 for seq in traces for t in seq):
        raise ValueError('individual request cannot fit')
    hot=warm(n,capacity) if initial is None else list(initial)
    assert len(hot)==len(n) and sum(hot)<=capacity and all(0<=r<=x for r,x in zip(hot,n))
    due=[seq[0].gap for seq in traces]; ends=[inf]*len(n); done=[False]*len(n)
    protect=[0]*len(n);priority=[0]*len(n);expiry=[inf]*len(n); touched=[i-len(n) for i in ids]
    gate=[0]*len(n); hinted=[False]*len(n);order=[];lane=None; now=0; dirty=True
    closed=any(len(seq)>1 for seq in traces)
    if driver is not None and closed:raise ValueError('real-file driver accepts fixed snapshots')
    if driver is not None:driver.setup(hot)
    paper=PaperState(policy,len(n),delta,params,paired=paired) if policy in PAPERS else None
    retry_at=inf
    plan_times=[]
    tried_now=set()
    attempt_time=None
    denials=0
    waits=[]; completed=[];log=[]
    reads=evicted=override=replanned=plan_ns=refusals=peak=0
    last_check=-1
    return_replans=0
    def record(event,i,**kw):
        if actions: log.append(dict(at=now,event=event,i=i,turn=turn[i],**kw))
    while not all(done):
        if paired and now!=attempt_time:
            tried_now.clear()
            attempt_time=now
        if paired and retry_at<=now:
            hinted=[False]*len(n)
            retry_at=inf
        for i in ids:
            if expiry[i]<=now: protect[i]=0;expiry[i]=inf
        if lane and ((driver is None and lane[0]==now) or (driver is not None and driver.ready())):
            _,i,k=lane;hot[i]+=k;lane=None
            if paired:touched[i]=now
            if driver is not None:driver.complete()
            if paper:paper.read_done(i,now)
            if hot[i]==n[i]: hinted[i]=True
            record('read_complete',i,pages=k)
        # Uses can begin at a tool return even during another session's I/O.
        while replanned:
            changed=False
            for i in ids:
                if not done[i] and ends[i]==inf and due[i]<=now and hot[i]==n[i]:
                    if paper:paper.end_turn(i,now)
                    waits.append(now-due[i])
                    record('resume',i,due=due[i],resident=hot[i])
                    ends[i]=now+traces[i][turn[i]].use
                    changed=True
            for i in ids:
                if not done[i] and ends[i]<=now:
                    record('release',i,pages=hot[i])
                    turn[i]+=1;ends[i]=inf;touched[i]=now
                    protect[i]=0
                    if turn[i]==len(traces[i]):
                        if driver is not None:driver.trim(i,0)
                        done[i]=True;hot[i]=0;completed.append(now)
                    else:
                        nxt=traces[i][turn[i]]
                        n[i]=nxt.pages
                        # Current physical prefix survives. Write newly generated pages
                        # through to storage; publish to host only if there is space.
                        reserved=lane[2] if lane else 0
                        free=capacity-sum(hot)-reserved
                        hot[i]=min(n[i],hot[i]+free)
                        due[i]=now+nxt.gap
                        record('tool_wait',i,deadline=due[i],resident=hot[i])
                    changed=True
                    if paired:hinted=[False]*len(n)
                    dirty = dirty or closed
            if not changed: break
        if all(done): break
        pending=[i for i in ids if not done[i] and ends[i]==inf]
        if refresh_on_return and lane is None and pending:
            if not dirty and now>last_check:
                arrivals=tuple(i for i in pending if last_check<due[i]<=now and hot[i]<n[i])
                if arrivals and (refresh_on_return is True or refresh_on_return(now, arrivals)):
                    dirty=True
                    return_replans+=1
                    record('refresh',arrivals[0],arrivals=arrivals)
            last_check=now
        if dirty and lane is None and pending:
            jobs=[(n[i],hot[i],max(0,due[i]-now),traces[i][turn[i]].estimate) for i in pending]
            # Other active uses physically lock pages. If one waiting prefix is too
            # large for current free capacity, plan optimistically for its release.
            active=sum(hot[i] for i in ids if ends[i]!=inf)
            planning_cap=max(max(j[0] for j in jobs),sum(j[1] for j in jobs),capacity-active)
            started=perf_counter_ns()
            p=decide(policy,jobs,planning_cap,delta)
            duration_ns=perf_counter_ns()-started
            plan_ns+=duration_ns;replanned+=1
            if paired:plan_times.append(duration_ns)
            order=[pending[j] for j in p.order]
            if trace_plans:
                record('plan',order[0],pending=pending,jobs=jobs,cap=planning_cap,order=order,keep=p.keep)
            for j,i in enumerate(pending):
                protect[i]=p.keep[j];gate[i]=now+p.delay[j]
                hinted[i]=False
                if policy=='C':
                    priority[i]=p.priorities[j] if p.kinds[j]=='pin' else 0
                    expiry[i]=now+p.ttls_us[j] if p.ttls_us[j] else inf
                    if p.kinds[j]=='demote':
                        evicted+=hot[i];hot[i]=0
                if mode=='force' and not paper and policy not in ('A','B','C','EAGER-LFD','MDD-Base'):
                    if driver is not None:driver.trim(i,protect[i])
                    evicted+=hot[i]-protect[i];hot[i]=protect[i]
            dirty=False
            if any(due[i]<=now and hot[i]==n[i] for i in pending):
                continue
        if paper:paper.observe(pending,n,hot,due,now,gate)
        future=[t for i,t in enumerate(ends) if not done[i] and now<t<inf]
        future.extend(expiry[i] for i in pending if now<expiry[i]<inf)
        future.extend(due[i] for i in pending if due[i]>now)
        if paired and paper:
            retry_at=paper.next_expiry(pending,now)
            if retry_at<inf:future.append(retry_at)
        if lane:
            future.append(lane[0])
        else:
            eligible=[i for i in order if i in pending and hot[i]<n[i] and i not in tried_now and
                      (due[i]<=now or (gate[i]<=now and not hinted[i]))]
            if not respect_order and (closed or (paired and mode=='soft')):
                eligible.sort(key=lambda i:due[i]>now)
            future.extend(gate[i] for i in pending if gate[i]>now and
                          (hot[i]<n[i] or (paired and policy=='TripleKV-Oracle' and i not in paper.admitted)))
            if eligible:
                i=paper.select(eligible,due,gate,now) if paper else eligible[0]
                need=n[i]-hot[i]
                free=capacity-sum(hot)
                unit=min(batch or need,need)
                if paper and policy=='TokenCake':
                    critical=sum(n[v]-hot[v] for v in pending if v!=i and due[v]<=now)
                    unit=paper.reserve(need,free,critical,batch,due[i]<=now)
                victims=[v for v in reversed(order) if v in pending and v!=i and hot[v]>protect[v]]
                if respect_order:
                    earlier=set(order[:order.index(i)])
                    victims=[v for v in victims if v not in earlier]
                if mode=='force' and not paper and policy not in ('A','B','C','EAGER-LFD','MDD-Base'):
                    victims=[]
                common_lru=paired and policy in ('MDD-Base','MDD-Exact','Marginal','Ours','E')
                if common_lru or (paired and policy in ('A','B')):
                    victims.sort(key=lambda v:(touched[v],v))
                elif policy in ('A','B','MDD-Base'):
                    victims.sort(key=lambda v:touched[v])
                if policy=='C': victims.sort(key=lambda v:(priority[v],touched[v]))
                if policy=='EAGER-LFD': victims.sort(key=lambda v:due[v],reverse=True)
                # One-page reads may be compressed between outside events when no
                # extra eviction is necessary: the slot sequence and completions
                # at all observable boundaries are identical.
                k=unit
                if batch==1 and free>1 and driver is None and policy not in ('TokenCake','MIA-style'):
                    until=min(future,default=inf)
                    k=min(need,free, max(1,(until-now)//delta) if until<inf else need)
                can_override=not future or (paired and mode=='soft' and due[i]<=now)
                shortfall=k-free-sum(hot[v]-protect[v] for v in victims)
                if fit_prefetch and not can_override and 0<shortfall<k:
                    k-=shortfall
                    shortfall=0
                if shortfall>0 and can_override:
                    # No future return/release can unblock this reservation. Log an
                    # explicit on-demand fallback, overriding the least preferred hold.
                    candidates=sorted(order,key=lambda v:(touched[v],v)) if paired else reversed(order)
                    for v in candidates:
                        if respect_order and v in earlier:continue
                        if v!=i and v in pending and protect[v]:
                            count=min(shortfall,protect[v]) if paired else protect[v]
                            override+=count;protect[v]-=count;shortfall-=count
                            if v not in victims: victims.append(v)
                            if paired and shortfall<=0:break
                if paper:
                    drops,accept=paper.evictions(i,max(0,k-free),victims,n,hot,protect,due,now,touched,k)
                else:
                    drops={};left=max(0,k-free);accept=True
                    for v in victims:
                        take=min(left,hot[v]-protect[v]);left-=take
                        if take:drops[v]=take
                        if not left:break
                if k>0 and accept and free+sum(drops.values())>=k:
                    for v,drop in drops.items():
                        hot[v]-=drop;free+=drop;evicted+=drop
                        if driver is not None: driver.trim(v,hot[v])
                        record('evict',v,pages=drop)
                    if driver is not None:driver.start(i,hot[i],k)
                    if paper:paper.read_started(i,now,due[i])
                    lane=(now+k*delta if driver is None else inf,i,k);reads+=k
                    peak=max(peak,sum(hot)+k)
                    record('read_start',i,pages=k)
                    future.append(lane[0])
                else:
                    refusals+=1
                    if paired:
                        tried_now.add(i)
                        record('read_denied',i,free=free,wanted=k)
                        if any(v!=i for v in eligible):future.append(now)
                    if (paper or paired) and due[i]>now:
                        denials+=1;hinted[i]=True
                        if not paired and any(v!=i for v in eligible):future.append(now)
        if not future: raise RuntimeError(('replay deadlock',policy,n,hot,protect,due,ends,now))
        assert sum(hot)+(lane[2] if lane else 0)<=capacity
        peak=max(peak,sum(hot)+(lane[2] if lane else 0))
        next_event=min(future)
        # A same-event retry must retain tried_now. Even a zero-length sleep
        # can advance the wall clock and put the denied request first again.
        if paired and next_event==now:
            continue
        now=next_event if driver is None else driver.advance(next_event)
    assert len(waits)==sum(map(len,traces))
    ordered=sorted(waits)
    diagnostics={}
    if paired:
        total=len(waits)
        diagnostics=dict(return_replans=return_replans,
                         p50_us=ordered[(50*total+99)//100-1],p99_us=ordered[(99*total+99)//100-1],
                         plan_p95_us=sorted(plan_times)[(95*len(plan_times)+99)//100-1]/1000,
                         replay_wall_ms=(perf_counter_ns()-replay_start)/1e6)
    return dict(J_us=sum(waits),mean_us=sum(waits)/len(waits),
                p95_us=ordered[(95*len(waits)+99)//100-1],max_us=max(waits),
                zeros=waits.count(0),recoveries=len(waits),read_pages=reads,evicted_pages=evicted,
                peak_pages=peak,overridden_pages=override,capacity_refusals=refusals,
                replans=replanned,plan_cpu_ms=plan_ns/1e6,makespan_us=max(completed),
                sum_jct_us=sum(completed),hint_denials=denials,events=log,**diagnostics)
