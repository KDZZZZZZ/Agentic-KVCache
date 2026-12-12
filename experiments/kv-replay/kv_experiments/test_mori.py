"""Run the upstream MORI scheduler against a protocol fixture, without a GPU."""
import argparse
import asyncio
import gzip
import json
import os
import socket
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import aiohttp
from aiohttp import web
from mori_replay import replay
from mori_suite import summarize

async def smoke(src):
    calls=[]
    async def endpoint(req):
        if req.path=='/metrics':
            return web.Response(text='sglang:max_total_num_tokens{model="fixture"} 65536\nsglang:hicache_host_total_tokens{model="fixture"} 65536\n')
        if req.path in ('/get_server_info','/server_info','/get_model_info'):
            return web.json_response({'internal_states':[{'max_total_num_tokens':65536}],'max_total_num_tokens':65536,'model_path':'fixture'})
        if req.path!='/v1/chat/completions':return web.json_response({'success':True})
        body=await req.json();calls.append(body.get('program_id'))
        s=web.StreamResponse(headers={'Content-Type':'text/event-stream'});await s.prepare(req)
        payload=dict(choices=[{'index':0,'delta':{'content':'x'},'finish_reason':'length'}],usage={'prompt_tokens':3,'completion_tokens':1,'total_tokens':4,'prompt_tokens_details':{'cached_tokens':0}})
        await s.write(('data: '+json.dumps(payload)+'\n\ndata: [DONE]\n\n').encode())
        return s
    app=web.Application();app.router.add_route('*','/{tail:.*}',endpoint);runner=web.AppRunner(app)
    await runner.setup();site=web.TCPSite(runner,'127.0.0.1',0);await site.start();backend=runner.addresses[0][1]
    sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close()
    env=os.environ.copy();env['PYTHONPATH']=str(src.resolve())
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with (root/'router.log').open('w') as log:
            proc=await asyncio.create_subprocess_exec(sys.executable,'-m','ThunderAgent','--backends',f'http://127.0.0.1:{backend}',
                  '--backend-type','sglang','--host','127.0.0.1','--port',str(port),'--metrics','--metrics-interval','.1',
                  '--scheduler-interval','.05',env=env,stdout=log,stderr=log)
            try:
                url=f'http://127.0.0.1:{port}'
                async with aiohttp.ClientSession() as client:
                    for _ in range(120):
                        if proc.returncode is not None:raise RuntimeError((root/'router.log').read_text()[-800:])
                        try:
                            async with client.get(url+'/health') as resp:
                                if resp.status==200:break
                        except aiohttp.ClientError:pass
                        await asyncio.sleep(.1)
                    messages=[{'role':'user','content':'fixture'}]
                    group=[dict(sid='test-mori',turns=[dict(messages=messages,input_tokens=3,output=1,gap_us=i*20000) for i in range(2)])]
                    fixture=root/'fixture.gz'
                    with gzip.open(fixture,'wt') as f:json.dump(group,f)
                    ok=await asyncio.wait_for(replay(SimpleNamespace(bundle=fixture,concurrency=1,url=url,model='fixture',log=root/'client.jsonl')),20)
                    assert ok and len(calls)==2
                    rec=[json.loads(l) for l in (root/'client.jsonl').read_text().splitlines()]
                    assert all(r['token_counts_match'] for r in rec if r['event']=='request')
                    assert rec[1]['due_us']==rec[0]['last_us']+20000
                    assert any(r['event']=='release' and r['status']==200 for r in rec)
                    metrics=summarize(rec)
                    assert metrics['restores']==1 and metrics['releases']==1 and metrics['length_mismatches']==0
                    Path('results/mori_protocol.json').write_text(json.dumps(dict(
                        commit='b4f6a1d50fe50a09b522f85333fa432871533690',actual='upstream ThunderAgent HTTP server',
                        backend='protocol fixture, no inference',requests=2,token_lengths_checked=True,program_released=True),indent=2))
            finally:
                if proc.returncode is None:proc.terminate();await proc.wait()
                await runner.cleanup()
    print('Pinned native MORI router passed two-turn contract')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('thunderagent_source',type=Path)
    asyncio.run(smoke(p.parse_args().thunderagent_source))
