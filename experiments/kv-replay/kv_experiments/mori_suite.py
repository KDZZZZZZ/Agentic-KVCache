"""Run the author's native MORI Engine + scheduler in isolation for each frozen pack."""
import argparse
import asyncio
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from gpu_analyze import quantile
from mori_replay import replay
from traces import MODEL,MODEL_REV


@contextmanager
def service(command, ready_url, log, timeout):
    from urllib.parse import urlparse
    addr=urlparse(ready_url)
    with socket.socket() as probe:
        probe.bind((addr.hostname,addr.port))
    with log.open('x') as stream:
        proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline=time.monotonic()+timeout
            while time.monotonic()<deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f'{command[0]} exited; see {log}')
                try:
                    with urllib.request.urlopen(ready_url,timeout=2) as response:
                        if response.status==200:break
                except OSError:
                    pass
                time.sleep(.5)
            else:raise TimeoutError(f'Readiness timed out; see {log}')
            yield
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()


def summarize(events):
    req=[r for r in events if r['event']=='request']
    restores=[r for r in req if r['turn']>0]
    ttft=[(r['first_us']-r['due_us'])/1000 for r in restores]
    ends=[r['jct_us']/1e6 for r in events if r['event']=='session_end']
    elapsed=(max(r['last_us'] for r in req)-min(r['sent_us'] for r in req))/1e6 if req else 0
    return dict(restores=len(restores),length_mismatches=sum(not r['token_counts_match'] for r in req),
                mean_ttft_ms=statistics.mean(ttft) if ttft else None,p95_ttft_ms=quantile(ttft,.95),
                mean_jct_s=statistics.mean(ends) if ends else None,
                output_tokens_per_s=sum(r['usage']['completion_tokens'] for r in req)/elapsed if elapsed else None,
                releases=sum(r['event']=='release' and r['status']==200 for r in events))


def run(a):
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('A CUDA GPU and the pinned native MORI installation are required.')
    router=shutil.which('thunderagent')
    if not router:raise SystemExit('Install ThunderAgent from the pinned MORI source first.')
    engine_url=f'http://127.0.0.1:{a.engine_port}'
    router_url=f'http://127.0.0.1:{a.router_port}'
    for pack in a.packs:
        group=a.output/f'mori-{pack}-ratio{a.host_ratio:g}';group.mkdir(parents=True,exist_ok=True)
        if any(json.loads(f.read_text()).get('status')=='finished' for f in group.glob('attempt-*/status.json')):
            continue
        i=1
        while (group/f'attempt-{i:03}').exists():i+=1
        folder=group/f'attempt-{i:03}';folder.mkdir()
        engine=[sys.executable,'-m','sglang.launch_server','--model-path',MODEL,'--revision',MODEL_REV,
            '--tp-size','1','--dtype','bfloat16','--port',str(a.engine_port),'--host','127.0.0.1',
            '--context-length','32768','--max-total-tokens',str(a.l1_tokens),'--max-running-requests','12',
            '--enable-hierarchical-cache','--hicache-write-policy','write_back','--hicache-ratio',str(a.host_ratio),
            '--schedule-policy','lpm','--enable-metrics','--enable-cache-report']
        proxy=[router,'--backends',engine_url,'--backend-type','sglang','--host','127.0.0.1',
               '--port',str(a.router_port),'--metrics']
        info=dict(status='starting',pack=pack,engine=engine,router=proxy,expected=72)
        meta=folder/'status.json';meta.write_text(json.dumps(info,indent=2))
        try:
            with service(engine,engine_url+'/health',folder/'engine.log',a.boot_timeout):
                with service(proxy,router_url+'/health',folder/'router.log',a.boot_timeout):
                    for route in ('/server_info','/get_server_info'):
                        try:
                            with urllib.request.urlopen(engine_url+route,timeout=5) as response:
                                server=json.load(response)
                            info['server_info']={k:server[k] for k in ('version','page_size','model_path','hicache_ratio',
                                'max_total_tokens','max_running_requests','schedule_policy') if k in server}
                            break
                        except (OSError,ValueError):
                            continue
                    client=SimpleNamespace(bundle=a.frozen/(pack+'.json.gz'),url=router_url,model=MODEL,
                                           concurrency=12,log=folder/'client.jsonl')
                    ok=asyncio.run(replay(client))
                    summary=summarize([json.loads(l) for l in client.log.read_text().splitlines()])
                    info.update(summary)
                    info['status']='finished' if ok and summary['restores']==72 else 'incomplete'
        except Exception as error:
            info.update(status='failed',error=str(error))
        finally:
            meta.write_text(json.dumps(info,indent=2)+'\n')
        print(pack,info['status'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=Path('mori-runs'))
    cli.add_argument('--frozen',type=Path,default=Path('frozen/mori'))
    cli.add_argument('--packs',nargs='+',choices=['cal','test1','test2','test3'],default=['cal','test1','test2','test3'])
    cli.add_argument('--host-ratio',type=float,default=1.0)
    cli.add_argument('--l1-tokens',type=int,default=32768)
    cli.add_argument('--engine-port',type=int,default=30000)
    cli.add_argument('--router-port',type=int,default=8300)
    cli.add_argument('--boot-timeout',type=int,default=900)
    run(cli.parse_args())
