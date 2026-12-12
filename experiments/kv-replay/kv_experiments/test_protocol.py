"""HTTP contract and clock tests with a simulated endpoint. No inference results."""
import asyncio
import json
import unittest
from pathlib import Path
from aiohttp import web,ClientSession
from gpu_replay import Engine,trial,clock


class Endpoint:
    def __init__(self):
        self.reads={};self.jobs={};self.calls=[];self.pending_at_arrival=0
    async def capabilities(self,req):
        return web.json_response(dict(success=True,data=dict(tp_size=1,engine_id='mock',engine_epoch='epoch',
           namespace='kv',experiment_pool={'host_tokens':18*64,'host_free_tokens':4*64,'device_tokens':512},
           public_protocol=dict(storage_backend='file',prefix={'page_size':64},
                                actions={f'sglang.{k}':['1.0'] for k in ('prefetch','pin','demote')}))))
    async def control(self,req):
        c=await req.json();kind=c['kind'];data={}
        if kind=='residency':
            target=c['target'];sid=target['cache_salt'];end=len(target['token_ids'])
            found=0 if c['location']['tier']=='gpu' else min(end,self.reads.get(sid,64))
            data={'items':[{'descriptor':dict(component='full',start_token=0,end_token=found)}] if found else []}
        elif kind=='submit':
            env=c['envelope'];action=env['actions'][0];op=action['action_type'].split('.')[-1]
            payload=action['payload'];sid=payload['target']['cache_salt'];end=len(payload['target']['token_ids'])
            assert end>0 and end%64==0
            if op=='prefetch':assert payload['source']['tier']=='storage' and payload['destination']['tier']=='host'
            self.calls.append(op);msg=env['message_id']
            self.jobs[msg]=(clock()+(145000 if op=='prefetch' else 0),op,sid,end)
            data=self.outcome(msg)
        elif kind=='query':data=self.outcome(c['message_id'])
        elif kind=='ack':self.jobs.pop(c['message_id'],None)
        return web.json_response(dict(success=True,data=data))
    def outcome(self,msg):
        finish,op,sid,end=self.jobs[msg]
        done=clock()>=finish
        if done and op=='prefetch':self.reads[sid]=end
        return {'results':[dict(ref={'message_id':msg},update={'quiescent':done,'status':'completed' if done else 'running'})]}
    async def generate(self,req):
        data=await req.json();sid=data['cache_salt'];length=data['sampling_params']['max_new_tokens']
        if any(job[1]=='prefetch' and job[0]>clock() for job in self.jobs.values()):self.pending_at_arrival+=1
        resp=web.StreamResponse(headers={'Content-Type':'text/event-stream'})
        await resp.prepare(req)
        for i in range(1,length+1):
            ids=[3] if sid=='a' else [3]*i
            msg=dict(output_ids=ids,meta_info=dict(completion_tokens=i,finish_reason='length' if i==length else None))
            await asyncio.sleep(.001)
            await resp.write(('data: '+json.dumps(msg)+'\n\n').encode())
        await resp.write(b'data: [DONE]\n\n');return resp


async def smoke():
    rows=[]
    for name in ['A','B','C','D','E','TripleKV-Oracle','Nalar','RR-Evict','MIA-style','CacheWise','Continuum','TokenCake']:
        ep=Endpoint();app=web.Application()
        app.router.add_get('/v1/kv/capabilities',ep.capabilities)
        app.router.add_post('/v1/kv/control',ep.control)
        app.router.add_post('/generate',ep.generate)
        runner=web.AppRunner(app);await runner.setup()
        site=web.TCPSite(runner,'127.0.0.1',0);await site.start()
        port=runner.addresses[0][1];events=[]
        def emit(event,**v):events.append(dict(event=event,**v))
        try:
            async with ClientSession() as http:
                engine=Engine(f'http://127.0.0.1:{port}',http,emit);await engine.discover()
                groups=[dict(sid=s,turns=[dict(ids=[idx]*((4+j)*64),gap_us=0 if not j else 60000,
                                               output=2) for j in range(3)]) for idx,s in enumerate(('a','b'),1)]
                assert await trial(engine,groups,name,15000,[20000]*3,0,emit)
        finally:await runner.cleanup()
        requests=[x for x in events if x['event']=='request']
        assert len(requests)==6
        for s in ('a','b'):
            seq=[r for r in requests if r['sid']==s]
            for last,cur in zip(seq,seq[1:]):
                assert cur['due_us']==last['last_us']+60000
                assert cur['sent_us']>=cur['due_us'] and cur['first_us']>=cur['sent_us']
                assert cur['actual_lcp_pages']==last['input_tokens']//64
        assert events[-1]['control_errors']==0
        if name=='A':assert not ep.calls
        if name in ('B','D','E','TripleKV-Oracle','Nalar','RR-Evict','CacheWise','MIA-style','TokenCake'):assert 'prefetch' in ep.calls and ep.pending_at_arrival>0
        rows.append(dict(policy=name,requests=len(requests),real_gpu=False,actions=ep.calls,
                         submits_during_inflight=ep.pending_at_arrival,control_errors=events[-1]['control_errors']))
    return rows


if __name__=='__main__':
    rows=asyncio.run(smoke())
    Path('results/http_contract.json').write_text(json.dumps(rows,indent=2))
    print(len(rows),'HTTP policy paths passed; deadlines were honored during simulated I/O.')
