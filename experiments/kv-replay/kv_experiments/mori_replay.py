"""Freeze original messages and replay them through the unmodified MORI ThunderAgent API."""
import argparse
import asyncio
import collections
import csv
import gzip
import io
import json
from pathlib import Path
from time import monotonic_ns
import aiohttp
from traces import PACKS,SHARDS,MODEL,renderer


def freeze(directory,out):
    import pyarrow.parquet as pq
    manifest=list(csv.DictReader(open('frozen/turns.csv')))
    wanted={(x['sid'],int(x['source_turn'])):(x['pack'],int(x['rank']),int(x['turn'])) for x in manifest}
    cursor=collections.Counter();groups={p:{} for p in PACKS}
    enc=renderer(directory)
    for name in SHARDS:
        pf=pq.ParquetFile(directory/name)
        for batch in pf.iter_batches(batch_size=24):
            for idx,sid in enumerate(batch.column('session_id').to_pylist()):
                turn=cursor[sid];cursor[sid]+=1
                if (sid,turn) not in wanted:continue
                pack,rank,j=wanted[sid,turn];row=batch.slice(idx,1).to_pylist()[0]
                groups[pack].setdefault(rank,{})[j]=row['input']
    for pack,grp in groups.items():
        with gzip.open('frozen/'+pack+'.json.gz','rt') as f:original=json.load(f)
        sessions=[]
        for rank,ss in enumerate(original):
            turns=[]
            for j,t in enumerate(ss['turns']):
                messages=grp[rank][j]
                # Keep OpenAI tool arguments as JSON strings on the wire.
                assert enc(json.loads(json.dumps(messages)),True)==t['ids']
                msg=[{k:v for k,v in m.items() if v is not None} for m in messages]
                turns.append(dict(messages=msg,input_tokens=len(t['ids']),gap_us=t['gap_us'],output=t['output']))
            sessions.append(dict(sid=ss['sid'],turns=turns))
        out.mkdir(exist_ok=True,parents=True)
        with (out/(pack+'.json.gz')).open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=3) as gz,io.TextIOWrapper(gz,encoding='utf8') as f:
            json.dump(sessions,f,separators=(',',':'),ensure_ascii=False)


async def replay(a):
    with gzip.open(a.bundle,'rt') as f:group=json.load(f)[:a.concurrency]
    now=lambda:monotonic_ns()//1000
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1500),read_bufsize=2**20) as http:
        with a.log.open('x',buffering=1) as log:
            def emit(event,**values):log.write(json.dumps(dict(event=event,at_us=now(),**values))+'\n')
            async def run(ss):
                sid=ss['sid'];due=now();start=due
                try:
                    for j,t in enumerate(ss['turns']):
                        await asyncio.sleep(max(0,(due-now())/1e6))
                        body=dict(model=a.model,messages=t['messages'],program_id=sid,temperature=0,
                                  max_tokens=t['output'],ignore_eos=True,stream=True,stream_options={'include_usage':True})
                        first=last=None;usage={};sent=now()
                        async with http.post(a.url+'/v1/chat/completions',json=body) as response:
                            response.raise_for_status()
                            async for line in response.content:
                                if not line.startswith(b'data:'):continue
                                line=line[5:].strip()
                                if line==b'[DONE]':break
                                row=json.loads(line);choices=row.get('choices',[])
                                if 'error' in row:raise RuntimeError(str(row['error']))
                                if choices and any(choices[0].get('delta',{}).get(k) for k in ('content','tool_calls','reasoning_content')):
                                    last=now();first=first or last
                                usage=row.get('usage') or usage
                        if first is None or 'completion_tokens' not in usage:raise ValueError('missing content/usage')
                        match=usage.get('prompt_tokens')==t['input_tokens'] and usage['completion_tokens']==t['output']
                        emit('request',sid=sid,turn=j,due_us=due,sent_us=sent,first_us=first,last_us=last,
                             token_counts_match=match,usage=usage)
                        if not match:
                            raise ValueError(f'frozen prompt/output lengths diverged for {sid} turn {j}')
                        if j+1<len(ss['turns']):due=last+ss['turns'][j+1]['gap_us']
                    emit('session_end',sid=sid,jct_us=last-start)
                finally:
                    async with http.post(a.url+'/programs/release',json={'program_id':sid}) as response:
                        emit('release',sid=sid,status=response.status)
                        response.raise_for_status()
            outcomes=await asyncio.gather(*(run(s) for s in group),return_exceptions=True)
            errors=[str(x) for x in outcomes if isinstance(x,BaseException)]
            emit('end',errors=errors)
            return not errors


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    f=sub.add_parser('freeze');f.add_argument('directory',type=Path);f.add_argument('--out',type=Path,default=Path('frozen/mori'))
    r=sub.add_parser('run');r.add_argument('--url',default='http://127.0.0.1:8300');r.add_argument('--model',default=MODEL)
    r.add_argument('--bundle',type=Path,required=True);r.add_argument('--log',type=Path,required=True);r.add_argument('--concurrency',type=int,default=12)
    a=p.parse_args()
    if a.cmd=='freeze':freeze(a.directory,a.out)
    else:raise SystemExit(0 if asyncio.run(replay(a)) else 1)
