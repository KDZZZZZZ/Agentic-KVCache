"""Actual pinned SGLang HiCacheFile API, CPU tensors, finite physical DRAM slots."""
import argparse
import asyncio
import hashlib
import json
import os
import random
import statistics
import tempfile
from pathlib import Path
from time import monotonic_ns
import torch
from sglang.srt.environ import envs
from sglang.srt.mem_cache.hicache_storage import HiCacheFile,HiCacheStorageConfig
from disk import PAGE_BYTES,execute,proc_reads
from page import solve,fixed


def verified(backend,i,buf,hashes):
    dest=torch.frombuffer(buf,dtype=torch.uint8)
    start=monotonic_ns()
    result=backend.get('page_'+str(i),dest)
    end=monotonic_ns()
    if result is None or hashlib.sha256(buf).digest()!=hashes[i]:
        raise IOError(f'HiCache page {i} failed content check')
    return start,end


def run(directory):
    torch.set_num_threads(1)
    rng=random.Random(66190);samples=[];rows=[]
    config=HiCacheStorageConfig(tp_rank=0,tp_size=1,pp_rank=0,pp_size=1,attn_cp_rank=0,attn_cp_size=1,
                    is_mla_model=False,enable_storage_metrics=False,is_page_first_layout=True,model_name='qwen-1.5b')
    with tempfile.TemporaryDirectory(dir=directory) as tmp, envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(tmp):
        backend=HiCacheFile(config,file_path=tmp)
        try:
            hashes=[]
            for i in range(80):
                data=bytearray(rng.randbytes(PAGE_BYTES));hashes.append(hashlib.sha256(data).digest())
                assert backend.set('page_'+str(i),torch.frombuffer(data,dtype=torch.uint8))
            files=sorted(Path(tmp).glob('*.bin'))
            assert len(files)==80
            for f in files:
                with f.open('rb') as stream: os.fsync(stream.fileno())
            def cold():
                for f in files:
                    with f.open('rb') as stream: os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            for mode in ('cold_hint','warm'):
                for rep in range(3):
                    ids=list(range(80));random.Random(601+rep).shuffle(ids)
                    buf=bytearray(PAGE_BYTES)
                    if mode=='cold_hint':cold()
                    else:
                        for i in ids:verified(backend,i,buf,hashes)
                    b=proc_reads();times=[]
                    for i in ids:
                        s,e=verified(backend,i,buf,hashes);times.append((e-s)/1000)
                    end=proc_reads()
                    samples.append(dict(mode=mode,rep=rep,logical_bytes=len(ids)*PAGE_BYTES,
                           process_read_bytes=end-b if end is not None and b is not None else None,
                           io_page_us=statistics.mean(times),latency_us=times))
            d=max(1,round(statistics.median(r['io_page_us'] for r in samples if r['mode']=='cold_hint')))
            meta=dict(backend='SGLang HiCacheFile',torch=torch.__version__,cuda_available=torch.cuda.is_available(),
                      page_bytes=PAGE_BYTES,baseline_page_us=d,allocated_bytes=sum(f.stat().st_blocks*512 for f in files),
                      logical_bytes=sum(f.stat().st_size for f in files),measurements=samples)
            Path('results/hicache_calibration.json').write_text(json.dumps(meta,indent=2))
            for label,cap in [('critical',10),('tight',8)]:
                jobs=[(4,0,4*d,4*d),(4,0,8*d,d),(cap,cap,16*d,d)]
                for rep in range(3):
                    configs=[(p,b) for p in ('D','E') for b in (1,4,0)]
                    random.Random(17+rep).shuffle(configs)
                    for policy,batch in configs:
                        p=solve(jobs,cap,d) if policy=='E' else fixed(jobs,cap,range(3),d)
                        row=asyncio.run(execute(backend,hashes,jobs,cap,p,batch,d,True,verified,cold))
                        rows.append(dict(backend='HiCacheFile',pressure=label,capacity=cap,rep=rep,policy=policy,
                                         batch=batch or 'whole',delta_us=d,**row))
        finally: backend.close()
    with open('results/hicache_disk.jsonl','w') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    print('HiCache local runs',len(rows),'calibrated us',d)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('.'))
    run(parser.parse_args().directory)
