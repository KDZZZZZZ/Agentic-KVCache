"""Closed-loop client for the pinned SGLang Engine and external A--E policies."""
import argparse
import asyncio
import gzip
import hashlib
import json
import os
import statistics
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import aiohttp
from e2 import bucket
from policies import decide
from traces import lcp
from paper_policies import PAPERS
from gpu_paper import Adviser


def clock():
    return time.monotonic_ns()//1000


def prefix_coverage(items,page):
    intervals=sorted((i['descriptor']['start_token'],i['descriptor']['end_token'])
                     for i in items if i['descriptor']['component']=='full' and
                     i['descriptor'].get('coverage_kind','tokens')=='tokens')
    return intervals


def extent(intervals,start=0):
    end=start
    for a,b in sorted(intervals):
        if a>end: break
        end=max(end,b)
    return end


class Engine:
    def __init__(self,base,session,emit):
        self.base=base.rstrip('/');self.http=session;self.emit=emit
        self.ctx={};self.page=None;self.capacity=None
    async def request(self,route,payload=None):
        async with self.http.request('GET' if payload is None else 'POST',self.base+route,json=payload) as r:
            data=await r.json(content_type=None)
            if r.status>=400 or not data.get('success',True):
                detail=str(data.get('error',data))[:350]
                operation=payload.get('kind') if payload else 'read'
                self.emit('api_rejection',route=route,operation=operation,http_status=r.status,detail=detail)
                if operation=='residency' and r.status==503 and 'In-flight cache copies' in detail:
                    raise SnapshotUnavailable(detail)
                raise RuntimeError(f'{route} HTTP {r.status}: {detail}')
            return data.get('data',data)
    async def discover(self):
        info=await self.request('/server_info')
        self.incremental_stream=bool(info.get('incremental_streaming_output',False))
        caps=await self.request('/v1/kv/capabilities')
        pub=caps['public_protocol']
        if caps['tp_size']!=1 or pub['storage_backend']!='file':
            raise ValueError('requires single-rank file-backed HiCache')
        if not {'sglang.pin','sglang.prefetch','sglang.demote'} <= set(pub['actions']):
            raise ValueError('missing native control actions')
        self.page=pub['prefix']['page_size']
        if self.page!=64: raise ValueError('frozen experiment expects 64-token pages')
        self.ctx={k:caps[k] for k in ('engine_id','engine_epoch','namespace')}
        self.ctx['caller_id']='kv-experiment'
        pool=caps['experiment_pool'];self.capacity=pool['host_tokens']//self.page
        self.emit('discovery',pool=pool,protocol=pub,context=self.ctx)
        return pool
    def target(self,sid,ids):
        return dict(kind='tokens',namespace=self.ctx['namespace'],cache_salt=sid,token_ids=ids)
    async def control(self,kind,**terms):
        return await self.request('/v1/kv/control',dict(context=self.ctx,kind=kind,**terms))
    async def coverage(self,sid,ids):
        if not ids:return [],[]
        async def get(tier):
            for delay in (.02,.05,None):
                try:
                    result=await self.control('residency',target=self.target(sid,ids),location={'tier':tier},limit=256)
                    break
                except SnapshotUnavailable:
                    self.emit('residency_unavailable',sid=sid,tier=tier,retry_after_s=delay)
                    if delay is None:raise
                    await asyncio.sleep(delay)
            return prefix_coverage(result['items'],self.page)
        return await asyncio.gather(get('gpu'),get('host'))
    async def action(self,kind,sid,ids,**payload):
        if not ids or len(ids)%self.page:raise ValueError('unaligned control prefix')
        msg=uuid.uuid4().hex
        if kind in ('prefetch','demote'):
            src,dst=('storage','host') if kind=='prefetch' else ('host','storage')
            payload.update(source={'tier':src},destination={'tier':dst})
            payload.setdefault('allow_partial',False)
        else:payload['location']={'tier':'host'}
        self.emit('action_submit',sid=sid,kind=kind,message_id=msg,end_token=len(ids),details=payload)
        payload['target']=self.target(sid,ids)
        action=dict(action_id='one',action_version='1.0',action_type='sglang.'+kind,payload=payload)
        r=await self.control('submit',envelope=dict(protocol_version='0.1',message_id=msg,actions=[action]))
        deadline=clock()+getattr(self, 'action_timeout_us', 10_000_000)
        while True:
            outcome=r['results'][0];update=outcome['update']
            if update.get('quiescent') and update['status'] not in ('received','queued','accepted','running','cancelling'):
                self.emit('action_end',sid=sid,kind=kind,message_id=msg,update=update,
                          public=outcome.get('public_result'))
                await self.control('ack',message_id=msg)
                return update['status']=='completed'
            if clock()>=deadline:
                self.emit('control_timeout',sid=sid,kind=kind,message_id=msg)
                await self.request('/v1/kv/control',{'kind':'cancel','ref':outcome['ref']})
                return False
            await asyncio.sleep(.005)
            r=await self.control('query',message_id=msg)
    async def generate(self,sid,ids,length):
        request_id=uuid.uuid4().hex
        body=dict(input_ids=ids,cache_salt=sid,rid=request_id,stream=True,
                  sampling_params=dict(temperature=0,max_new_tokens=length,min_new_tokens=length,ignore_eos=True))
        sent=clock();first=last=None;out=[];meta={};finished=False
        async with self.http.post(self.base+'/generate',json=body) as resp:
            resp.raise_for_status()
            async for line in resp.content:
                if not line.startswith(b'data:'): continue
                line=line[5:].strip()
                if line==b'[DONE]':break
                row=json.loads(line)
                if 'error' in row:raise RuntimeError(str(row['error'])[:400])
                meta=row['meta_info']
                chunk=row.get('output_ids',[])
                prior=len(out)
                if self.incremental_stream:
                    out.extend(chunk)
                else:
                    # Non-incremental intermediate frames may carry newer cumulative IDs
                    # than their metadata counter when the tokenizer coalesces updates.
                    if len(chunk)<prior or chunk[:prior]!=out:
                        raise ValueError(f'changed cumulative output prefix for {request_id}')
                    out=list(chunk)
                if len(out)>prior:
                    last=clock()
                    if first is None:first=last
                finished=meta.get('finish_reason') is not None
        if not finished or first is None or len(out)!=length or meta['completion_tokens']!=length:
            raise RuntimeError(f'incomplete fixed-length stream: {len(out)}/{length}')
        meta['experiment_rid']=request_id
        return sent,first,last,out,meta


@dataclass(eq=False)
class Wait:
    sid: str
    ids: list
    due: int
    use: int
    retry_at: int = 0
    attempted: tuple = ()
    tries: int = 0


class SnapshotUnavailable(RuntimeError):
    """The native read-only residency projection cannot sample an in-flight copy."""


class Controller:
    def __init__(self,engine,name,delta,batch,emit):
        self.e=engine;self.name=name;self.delta=delta;self.batch=batch;self.emit=emit
        self.pending={};self.claims={};self.changed=asyncio.Event();self.stop=False
        self.errors=0
        self.missed_snapshots=0
        self.adviser=Adviser(name,delta) if name in PAPERS else None
    def wait(self,w): self.pending[w.sid]=w;self.changed.set()
    def arrive(self,sid):
        self.pending.pop(sid,None);self.changed.set()
        if self.adviser:self.adviser.remove(sid,clock())

    async def unpin(self,sid):
        claim=self.claims[sid]
        w,end,cid,_=claim
        ok=await self.e.action('pin',sid,w.ids[:end],mode='release',claim_id=cid,revision=2)
        if ok: self.claims.pop(sid,None)
        else:self.errors+=1
        return ok

    async def tick(self):
        for sid,(state,*_) in list(self.claims.items()):
            if self.pending.get(sid) is not state: await self.unpin(sid)
        group=list(self.pending.values())
        if not group:return
        observed=await asyncio.gather(*(self.e.coverage(w.sid,w.ids) for w in group))
        t=clock();page=self.e.page; jobs=[];seen=[]
        for w,(gpu,host) in zip(group,observed):
            if self.pending.get(w.sid) is not w:continue
            if self.adviser:self.adviser.see(w,gpu,host,t,page)
            gpu_end=extent(gpu)//page
            both=extent(gpu+host)//page
            n=len(w.ids)//page-gpu_end
            r=min(n,max(0,both-gpu_end))
            self.emit('observation',sid=w.sid,target_pages=len(w.ids)//page,gpu_pages=gpu_end,
                      covered_pages=both,host_prefix_pages=extent(host)//page,host_only_pages=r,
                      remaining_us=max(0,w.due-t))
            if 0<n<=self.e.capacity:
                jobs.append((n,r,max(0,w.due-t),w.use))
                seen.append((w,gpu_end,extent(host)//page))
        if self.name=='A' or not jobs:return
        if sum(j[1] for j in jobs)>self.e.capacity:
            self.emit('stale_or_shared_snapshot');return
        before=clock()
        p=await asyncio.to_thread(decide,self.name,jobs,self.e.capacity,self.delta)
        desired=None;target_read=None
        if self.adviser:
            caps=await self.e.request('/v1/kv/capabilities')
            free=caps['experiment_pool']['host_free_tokens']//page
            desired,target_read=self.adviser.advise(seen,jobs,free,t,self.batch)
        self.emit('plan',duration_us=clock()-before,policy=self.name,jobs=jobs,
                  session_ids=[w.sid for w,_,_ in seen],order=p.order,keep=p.keep)
        for j in p.order:
            w,g,h=seen[j];n,r,_,_=jobs[j]
            if self.pending.get(w.sid) is not w: continue
            kind=p.kinds[j] if self.name=='C' else ''
            hard=(p.keep[j]>0)
            priority=p.priorities[j] if self.name=='C' and kind=='pin' else 0
            end=(g+(r if priority else p.keep[j]))*page if hard or priority else 0
            if desired is not None:
                floor,priority=desired[j];hard=False
                end=(g+floor)*page if floor else 0
            if end>h*page: end=0  # PIN requires an existing continuous host prefix.
            old=self.claims.get(w.sid)
            if old and (old[1]!=end or old[3]!=priority):
                if not await self.unpin(w.sid):continue
            if end and w.sid not in self.claims and self.pending.get(w.sid) is w:
                cid=uuid.uuid4().hex;options={}
                if hard:
                    ttl=p.ttls_us[j] if self.name=='C' else max(50_000,w.due-clock()+50_000)
                    options['ttl_seconds']=max(.001,ttl/1e6)
                if priority:options['priority']=priority
                ok=await self.e.action('pin',w.sid,w.ids[:end],mode='acquire',claim_id=cid,revision=1,**options)
                if ok:self.claims[w.sid]=(w,end,cid,priority)
                else:self.errors+=1
        for j in p.order:
            w,g,h=seen[j];n,r,_,_=jobs[j]
            kind=p.kinds[j] if self.name=='C' else ''
            if self.pending.get(w.sid) is not w or w.due<=clock():continue
            if self.adviser:
                if target_read is None or j!=target_read[0]: continue
                op='prefetch';target=(g+target_read[1])*page
            elif kind=='demote':
                if h==0:continue
                op='demote';target=min(len(w.ids),h*page)
            else:
                if r==n or (self.name=='C' and kind in ('pin','keep')):continue
                if t+p.delay[j]>clock()+1000:continue
                op='prefetch'
                target=(g+(n if not self.batch else min(n,r+self.batch)))*page
            sig=(op,target,g,r)
            if sig!=w.attempted:w.attempted=sig;w.tries=0
            if w.tries>=3 or clock()<w.retry_at:continue
            w.tries+=1
            ok=await self.e.action(op,w.sid,w.ids[:target])
            if not ok:self.errors+=1
            elif self.adviser:
                index=self.adviser.key(w.sid)
                self.adviser.rule.read_started(index,clock(),w.due)
                self.adviser.rule.read_done(index,clock())
            w.retry_at=clock()+20_000
            break  # Single proactive I/O lane. Reobserve before the next dispatch.

    async def run(self):
        while not self.stop:
            self.changed.clear()
            try:await self.tick()
            except SnapshotUnavailable as err:
                self.missed_snapshots+=1
                self.emit('snapshot_unavailable',detail=str(err),pending=len(self.pending))
            except (aiohttp.ClientError,ValueError,RuntimeError,KeyError,TimeoutError) as err:
                self.errors+=1;self.emit('control_error',error=str(err)[:400])
            try:await asyncio.wait_for(self.changed.wait(),timeout=.02)
            except TimeoutError:pass
        for sid in list(self.claims):
            try:await self.unpin(sid)
            except Exception as err:self.errors+=1;self.emit('cleanup_error',sid=sid,error=str(err))


async def trial(engine,group,policy,delta,uses,batch,emit,prepare=None):
    ctl=Controller(engine,policy,delta,batch,emit);page=engine.page
    # Same deterministic priming sequence in a newly started Engine and file directory.
    for sess in group:
        t=sess['turns'][0]
        await engine.generate(sess['sid'],t['ids'],1)
    initial={}
    for sess in group:
        ids=sess['turns'][0]['ids'];ids=ids[:len(ids)//page*page]
        gpu,host=await engine.coverage(sess['sid'],ids)
        initial[sess['sid']]=dict(gpu=gpu,host=host)
    if prepare is not None:
        emit('cache_preparation',**await asyncio.to_thread(prepare))
    emit('warm_state',coverage=initial)
    background=asyncio.create_task(ctl.run())
    async def session(sess):
        sid=sess['sid'];due=clock();session_start=due;prev=[]
        for j,t in enumerate(sess['turns']):
            if j:await asyncio.sleep(max(0,(due-clock())/1e6))
            ctl.arrive(sid)
            actual_reuse=lcp(prev,t['ids'])//page if j else 0
            sent,first,last,output,meta=await engine.generate(sid,t['ids'],t['output'])
            prev=t['ids']+output
            emit('request',sid=sid,rid=meta['experiment_rid'],turn=j,due_us=due,sent_us=sent,first_us=first,last_us=last,
                 input_tokens=len(t['ids']),output_tokens=len(output),actual_lcp_pages=actual_reuse,
                 output_sha=hashlib.sha256(json.dumps(output).encode()).hexdigest(),
                 meta={k:meta[k] for k in ('cached_tokens','cached_tokens_details','e2e_latency',
                     'queue_time','completion_tokens','finish_reason') if k in meta})
            if j+1<len(sess['turns']):
                gap=sess['turns'][j+1]['gap_us'];due=last+gap
                known=len(t['ids'])//page
                # Conservative, verified prior-input prefix; no tokens from the next prompt.
                ctl.wait(Wait(sid,t['ids'][:known*page],due,uses[bucket(known)]))
                emit('tool_wait',sid=sid,turn=j,start_us=last,due_us=due)
        emit('session_end',sid=sid,jct_us=last-session_start)
    try:
        outcomes=await asyncio.gather(*(session(s) for s in group),return_exceptions=True)
        bad=[(s['sid'],str(e)) for s,e in zip(group,outcomes) if isinstance(e,BaseException)]
        for sid,err in bad:emit('request_failure',sid=sid,error=err)
    finally:
        ctl.stop=True;ctl.changed.set();await background
    emit('trial_end',request_failures=len(bad),control_errors=ctl.errors,
         missed_snapshot_ticks=ctl.missed_snapshots)
    return not bad


async def live(a):
    with gzip.open(a.bundle,'rt') as f:group=json.load(f)[:a.concurrency]
    a.log.parent.mkdir(parents=True,exist_ok=True)
    with a.log.open('x',buffering=1) as f:
        def emit(event,**values): f.write(json.dumps(dict(event=event,at_us=clock(),**values))+'\n')
        emit('arguments',policy=a.policy,delta_us=a.page_us,use_us=a.use_us,batch=a.batch,
             bundle=str(a.bundle),concurrency=len(group))
        timeout=aiohttp.ClientTimeout(total=a.timeout)
        headers={}
        if os.environ.get('SGLANG_API_KEY'):headers['Authorization']='Bearer '+os.environ['SGLANG_API_KEY']
        async with aiohttp.ClientSession(timeout=timeout,headers=headers,read_bufsize=2**20) as http:
            engine=Engine(a.url,http,emit)
            await engine.discover()
            protocol_probe=getattr(a,'protocol_probe',None)
            if protocol_probe is not None:
                await protocol_probe(engine)
            return await trial(engine,group,a.policy,a.page_us,a.use_us,a.batch,emit,getattr(a,'prepare',None))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',required=True);p.add_argument('--policy',choices=list('ABCDE')+list(PAPERS),required=True)
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--log',type=Path,required=True)
    p.add_argument('--concurrency',type=int,default=12);p.add_argument('--page-us',type=int,required=True)
    p.add_argument('--use-us',type=int,nargs=3,required=True);p.add_argument('--batch',type=int,default=0)
    p.add_argument('--timeout',type=float,default=600)
    args=p.parse_args()
    raise SystemExit(0 if asyncio.run(live(args)) else 1)
