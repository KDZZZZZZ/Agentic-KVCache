"""Randomized, restartable single-GPU trials, with a fresh Engine and L3 per attempt."""
import argparse
import asyncio
import csv
import json
import os
import random
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from e1 import write_csv
from gpu_replay import live
from traces import MODEL,MODEL_REV,SEED

DEBUG_MODEL='Qwen/Qwen2.5-0.5B-Instruct'
DEBUG_REV='7ae557604adf67be50417f59c2c2f167def9a775'


def matrix(design="original",extra=None):
    rng=random.Random(SEED);rows=[]
    for phase,packs,tiers in [('pilot',['cal'],['critical']),('formal',['test1','test2','test3'],['ample','critical','tight'])]:
        for tier in tiers:
            for pack in packs:
                choices=(list('ABCDE') if design=='original' else ['A','TripleKV-Oracle','Nalar','RR-Evict','MIA-style','E'])
                if design=='paper' and extra:choices.append(extra)
                rng.shuffle(choices)
                for pos,policy in enumerate(choices,1):
                    rows.append(dict(run_id=f'{design}_{phase}_{tier}_{pack}_{policy}',phase=phase,tier=tier,
                                     pack=pack,order_in_group=pos,policy=policy,concurrency=12,restores=72))
    return rows


def server_io(startpid):
    import psutil
    try:procs=[psutil.Process(startpid)]+psutil.Process(startpid).children(recursive=True)
    except psutil.NoSuchProcess:return {}
    result={}
    for proc in procs:
        try:result[str(proc.pid)]=proc.io_counters().read_bytes
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    return result


def information(url):
    with urllib.request.urlopen(url+'/server_info',timeout=5) as f:
        data=json.load(f)
    # Only persist configuration fields relevant to reproducibility.
    keys=('model_path','revision','dtype','tp_size','page_size','max_total_tokens','max_running_requests',
          'hicache_ratio','hicache_size','hicache_write_policy','hicache_storage_backend','hicache_io_backend',
          'hicache_mem_layout','context_length','radix_eviction_policy','version','incremental_streaming_output')
    return {k:data[k] for k in keys if k in data}


def prepare_files(directory,mode):
    files=list(Path(directory).rglob('*.bin'))
    size=0
    for path in files:
        with path.open('rb') as stream:
            size+=os.fstat(stream.fileno()).st_size
            if mode=='cold_hint':
                os.fsync(stream.fileno())
                os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    return dict(mode=mode,files=len(files),logical_bytes=size)


def attempt(row,a,cfg):
    dest=a.output/row['run_id'];dest.mkdir(parents=True,exist_ok=True)
    old=sorted(dest.glob('attempt-*/status.json'))
    if any(json.loads(f.read_text()).get('status')=='finished' for f in old):
        print('Completed attempt already exists',row['run_id']);return
    ix=1
    while (dest/f'attempt-{ix:03}').exists():ix+=1
    dest=dest/f'attempt-{ix:03}';dest.mkdir()
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        probe.bind(('127.0.0.1',a.port))
    conn=f'http://127.0.0.1:{a.port}'
    debug=row['phase']=='debug'
    env=os.environ.copy()
    status=dict(status='starting',row=row);t=time.monotonic()
    # Only this attempt's own process group and temporary data are managed.
    with tempfile.TemporaryDirectory(dir=a.storage_root,prefix='kvtrial-') as l3:
        env.update(SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=l3,KV_EXPERIMENT_LOG=str((dest/'engine-io.jsonl').resolve()))
        for key in ('SGLANG_TEST_HICACHE_BACKEND_RANDOM_DELAY','SGLANG_TEST_HICACHE_BACKEND_RANDOM_FAILURE'):
            env.pop(key,None)
        cap=cfg['capacity'][row['tier']]
        model_path=getattr(a,'model_path',None) or (DEBUG_MODEL if debug else MODEL)
        opts=[sys.executable,'-m','sglang.launch_server','--model-path',str(model_path),
              '--revision',DEBUG_REV if debug else MODEL_REV,'--host','127.0.0.1','--port',str(a.port),'--tp-size','1',
              '--dtype','bfloat16','--page-size','64','--context-length',str(getattr(a,'context_length',32768)),
              '--max-total-tokens',str(a.l1_tokens),'--max-running-requests',str(a.max_running),
              '--enable-hierarchical-cache','--hicache-storage-backend','file','--hicache-ratio',str(cap*64/a.l1_tokens),
              '--hicache-io-backend','direct','--hicache-mem-layout','page_first_direct',
              '--hicache-write-policy','write_through','--radix-eviction-policy','lru',
              '--stream-interval','1','--enable-cache-report','--enable-request-time-stats-logging',
              '--kv-control-config',json.dumps(dict(namespace='kv-replay-v1',engine_id='one'))]
        opts.extend(getattr(a,'engine_args',()))
        status['command']=opts
        (dest/'status.json').write_text(json.dumps(status,indent=2))
        with (dest/'server.log').open('w') as serverlog:
            server=subprocess.Popen(opts,env=env,stdout=serverlog,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                until=t+a.boot_timeout
                while time.monotonic()<until:
                    if server.poll() is not None: raise RuntimeError('Engine exited. See server.log')
                    try:
                        status['server_info']=information(conn);break
                    except (OSError,ValueError):time.sleep(.5)
                else:raise TimeoutError('Engine readiness timed out')
                before=server_io(server.pid)
                post_prime={}
                def prepare():
                    outcome=prepare_files(l3,a.cache_state)
                    post_prime.update(server_io(server.pid))
                    return outcome
                args=SimpleNamespace(url=conn,bundle=a.frozen/(row['pack']+'.json.gz'),policy=row['policy'],
                            log=dest/'client.jsonl',concurrency=row['concurrency'],page_us=cfg['page_us'],
                            use_us=cfg['service_us_by_bucket'],batch=a.batch,timeout=a.request_timeout,prepare=prepare,
                            protocol_probe=getattr(a,'protocol_probe',None))
                ok=asyncio.run(live(args))
                after=server_io(server.pid)
                status.update(status='finished' if ok else 'request_failures',io_start=before,io_end=after,
                              process_read_bytes=sum(after[k]-before[k] for k in before.keys() & after.keys()),
                              process_read_bytes_after_prime=sum(after[k]-post_prime[k] for k in post_prime.keys() & after.keys()))
            except (Exception,KeyboardInterrupt) as err:
                status.update(status='failed',error=str(err))
                if isinstance(err,KeyboardInterrupt):raise
            finally:
                if server.poll() is None:
                    os.killpg(server.pid,signal.SIGTERM)
                    try:server.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(server.pid,signal.SIGKILL);server.wait()
                status['wall_s']=time.monotonic()-t
                (dest/'status.json').write_text(json.dumps(status,indent=2))
    print(row['run_id'],status['status'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['matrix','debug','pilot','formal'])
    p.add_argument('--design',choices=['paper','original'],default='paper')
    p.add_argument('--config',type=Path,default=Path('results/cpu_config.json'))
    p.add_argument('--output',type=Path,default=Path('gpu_runs'))
    p.add_argument('--frozen',type=Path,default=Path('frozen'));p.add_argument('--storage-root',type=Path,default=Path('.'))
    p.add_argument('--l1-tokens',type=int,default=32768);p.add_argument('--max-running',type=int,default=12)
    p.add_argument('--port',type=int,default=30000);p.add_argument('--batch',type=int,default=0)
    p.add_argument('--cache-state',choices=['as_written','cold_hint'],default='cold_hint')
    p.add_argument('--boot-timeout',type=int,default=900);p.add_argument('--request-timeout',type=int,default=1200)
    p.add_argument('--run-id')
    a=p.parse_args()
    selected=json.loads(Path('results/paper_gpu_selection.json').read_text())['selected'] if a.design=='paper' else None
    rows=matrix(a.design,selected)
    if a.phase=='matrix':
        write_csv('gpu/run_matrix.csv' if a.design=='original' else 'gpu/paper_matrix.csv',rows)
    else:
        import torch
        if not torch.cuda.is_available():p.exit(2,'CUDA GPU required for live inference.\n')
        cfg=json.loads(a.config.read_text());a.storage_root.mkdir(parents=True,exist_ok=True)
        if a.phase=='debug':
            rows=[dict(rows[0],run_id='debug_0.5B_cal_E',phase='debug',policy='E',concurrency=2,restores=12)]
        else:rows=[r for r in rows if r['phase']==a.phase]
        for row in rows:
            if not a.run_id or row['run_id']==a.run_id:attempt(row,a,cfg)
