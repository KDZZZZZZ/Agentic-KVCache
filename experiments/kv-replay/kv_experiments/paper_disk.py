"""Online external-policy replay on SGLang HiCacheFile with physical host slots."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import tempfile
import time
from pathlib import Path

import torch
from sglang.srt.environ import envs
from sglang.srt.mem_cache.hicache_storage import HiCacheFile,HiCacheStorageConfig
from disk import PAGE_BYTES,proc_reads
from e2 import load,calibrate,shape,one_snapshot
from native_disk import verified
from paper_experiments import SSD
from simulator import simulate


class RealDriver:
    def __init__(self,backend,files,hashes,sizes,capacity,lane,*,page_bytes=PAGE_BYTES,cold_hint=True,measure_delivery=False):
        self.backend=backend;self.files=files;self.hashes=hashes;self.lane=lane
        self.cold_hint=cold_hint
        self.delivery=[] if measure_delivery else None
        self.offset=[];total=0
        for n in sizes:self.offset.append(total);total+=n
        self.bufs=[[] for _ in sizes];self.slots=[bytearray(page_bytes) for _ in range(capacity)]
        self.future=None;self.reads=0;self.read_us=0;self.reserved=None
    def setup(self,hot):
        for i,r in enumerate(hot):
            for j in range(r):
                buf=self.slots.pop()
                verified(self.backend,self.offset[i]+j,buf,self.hashes)
                self.bufs[i].append(buf)
        if self.cold_hint:
            for p in self.files:
                with p.open('rb') as stream:os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        self.bytes0=proc_reads();self.origin=time.monotonic_ns()
    def now(self):return (time.monotonic_ns()-self.origin)//1000
    def trim(self,i,length):
        self.slots.extend(self.bufs[i][length:]);del self.bufs[i][length:]
    def start(self,i,offset,k):
        assert self.future is None and len(self.bufs[i])==offset and len(self.slots)>=k
        submitted=time.monotonic_ns() if self.delivery is not None else 0
        reserved=[self.slots.pop() for _ in range(k)];self.reserved=(i,reserved)
        def work():
            started=time.monotonic_ns() if self.delivery is not None else 0
            timings=[]
            for idx,buf in enumerate(reserved,self.offset[i]+offset):
                a,b=verified(self.backend,idx,buf,self.hashes);timings.append((b-a)/1000)
            return timings,submitted,started
        self.future=self.lane.submit(work)
    def ready(self):return self.future is not None and self.future.done()
    def complete(self):
        times,submitted,started=self.future.result()
        i,bufs=self.reserved;self.bufs[i].extend(bufs)
        if self.delivery is not None:
            visible=time.monotonic_ns()
            queue=(started-submitted)/1000
            read=sum(times)
            elapsed=(visible-submitted)/1000
            self.delivery.append(dict(pages=len(bufs),queue_us=queue,get_us=read,
                                      delivery_us=elapsed-queue-read,effective_us=elapsed))
        self.reads+=len(times);self.read_us+=sum(times);self.future=None;self.reserved=None
    def advance(self,t):
        delay=max(0,(t-self.now())/1e6) if t!=float('inf') else None
        if self.future is not None:
            try:self.future.result(timeout=delay)
            except concurrent.futures.TimeoutError:pass
        elif delay is not None:time.sleep(delay)
        else:raise RuntimeError('no real read or timed event')
        return self.now()


def run(directory,dest,repetitions=3):
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    torch.set_num_threads(1)
    packs=load();_,u=calibrate(packs['cal']);j=3
    workset=sum(s[j].pages for s in shape(packs['cal'][:8],u))
    caps={tier:round(workset*f) for tier,f in [('critical',.9),('tight',.55)]}
    d=json.loads(Path('results/hicache_calibration.json').read_text())['baseline_page_us']
    seen=set()
    if dest.exists():
        for line in dest.read_text().splitlines():
            r=json.loads(line)
            if r['status']=='complete':seen.add((r['pack'],r['tier'],r['policy'],r['rep']))
    config=HiCacheStorageConfig(0,1,0,1,0,1,False,False,True,'qwen-1.5b')
    for pi,pk in enumerate(('cal','test1','test2','test3')):
        rep_ids=range(1 if pk=='cal' else repetitions)
        if all((pk,t,p,rep) in seen for rep in rep_ids for t in caps for p in SSD):continue
        seq=shape(packs[pk][:8],u)
        sizes=[a[j].pages for a in seq]
        with tempfile.TemporaryDirectory(dir=directory) as tmp,envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(tmp):
            store=HiCacheFile(config,file_path=tmp);rng=random.Random(410+pi);hashes=[]
            try:
                for idx in range(sum(sizes)):
                    data=bytearray(rng.randbytes(PAGE_BYTES));hashes.append(hashlib.sha256(data).digest())
                    assert store.set('page_'+str(idx),torch.frombuffer(data,dtype=torch.uint8))
                files=sorted(Path(tmp).glob('*.bin'))
                assert len(files)==sum(sizes)
                for f in files:
                    with f.open('rb') as stream:os.fsync(stream.fileno())
                alloc=sum(f.stat().st_blocks*512 for f in files)
                for rep in rep_ids:
                    for ti,(tier,cap) in enumerate(caps.items()):
                        snap,_,hot=one_snapshot(seq,j,cap)
                        order=list(SSD);random.Random(20261210+pi*10+ti+rep*1000).shuffle(order)
                        for idx,method in enumerate(order):
                            if (pk,tier,method,rep) in seen:continue
                            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as lane:
                                driver=RealDriver(store,files,hashes,sizes,cap,lane)
                                obs=simulate(snap,cap,d,method,batch=16,mode='soft',initial=hot,actions=True,driver=driver)
                                end=proc_reads()
                                assert obs['read_pages']==driver.reads and not any(driver.bufs)
                                row=dict(pack=pk,tier=tier,policy=method,order=idx,rep=rep,concurrency=8,turn=j,
                                    capacity=cap,page_us=d,page_bytes=PAGE_BYTES,allocated_file_bytes=alloc,
                                    logical_read_bytes=driver.reads*PAGE_BYTES,read_service_us=driver.read_us,
                                    process_read_bytes=end-driver.bytes0 if end is not None and driver.bytes0 is not None else None,
                                    status='complete',**obs)
                            del driver
                            with dest.open('a') as stream:stream.write(json.dumps(row,separators=(',',':'))+'\n')
                        print('disk pack',pk,tier,rep,flush=True)
            finally:store.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,default=Path('results/paper_disk.jsonl'))
    p.add_argument('--repetitions',type=int,default=3,help='number of held-out repetitions; calibration is frozen after one')
    a=p.parse_args();run(a.directory,a.out,a.repetitions)
