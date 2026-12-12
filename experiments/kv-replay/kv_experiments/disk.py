"""Single-reader, bounded-DRAM local-file diagnostic using actual page buffers."""
import argparse
import asyncio
import csv
import hashlib
import json
import os
import random
import statistics
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic_ns

from page import fixed, solve

PAGE_BYTES = 64 * 28 * 2 * 128 * 2 * 2  # tokens, layers, KV heads, head dim, K/V, bf16
CLOCK = 1_000_000_000


def proc_reads():
    try:
        return int(dict(line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())['read_bytes'])
    except (KeyError, OSError): return None


def read_page(fd,index,buf,digests):
    before=monotonic_ns()
    count=os.preadv(fd,[buf],index*PAGE_BYTES)
    after=monotonic_ns()
    if count != PAGE_BYTES or hashlib.sha256(buf).digest() != digests[index]:
        raise IOError(f'wrong page {index}, bytes {count}')
    return before,after


async def execute(fd,digests,jobs,capacity,plan,batch,d_us,cold,reader=read_page,drop=None):
    # All policies start with identical physical warm pages, then apply retention.
    free=[bytearray(PAGE_BYTES) for _ in range(capacity)]
    buffers=[[] for _ in jobs]
    offsets=[]
    total=0
    for i,(n,r,w,u) in enumerate(jobs):
        offsets.append(total)
        for j in range(r):
            buf=free.pop()
            reader(fd,total+j,buf,digests)
            buffers[i].append(buf)
        total+=n
    for i,k in enumerate(plan.keep):
        free.extend(buffers[i][k:])
        del buffers[i][k:]
    if cold:
        if drop is None: os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
        else: drop()
    changed=asyncio.Event()
    ready=[asyncio.Event() for _ in jobs]
    starts=[0]*len(jobs)
    records=[]
    log=[]
    phys=proc_reads()
    origin=monotonic_ns()
    def now(): return (monotonic_ns()-origin)/1000
    async def until(t): await asyncio.sleep(max(0,(t-now())/1e6))
    async def use(i):
        n,_,w,u=jobs[i]
        await until(w)
        await ready[i].wait()
        starts[i]=now()
        await until(starts[i]+u)
        assert len(buffers[i])==n
        free.extend(buffers[i])
        buffers[i].clear()
        log.append(dict(event='release',job=i,pages=n,at_us=now()))
        changed.set()
    for i,(n,_,_,_) in enumerate(jobs):
        if len(buffers[i])==n: ready[i].set()
    consumers=[asyncio.create_task(use(i)) for i in range(len(jobs))]
    peak=capacity-len(free)
    with ThreadPoolExecutor(max_workers=1) as lane:
        for i in plan.order:
            n=jobs[i][0]
            j=plan.keep[i]
            while j<n:
                size=min((batch or n),n-j)
                while len(free)<size:
                    changed.clear()
                    if not any(e.is_set() and not c.done() for e,c in zip(ready,consumers)):
                        for c in consumers: c.cancel()
                        await asyncio.gather(*consumers,return_exceptions=True)
                        return dict(status='admission_deadlock',logical_pages=len(records),peak_pages=peak,
                                    starts_us=[],events=log)
                    await changed.wait()
                chunk=[free.pop() for _ in range(size)]
                peak=max(peak,capacity-len(free))
                log.append(dict(event='allocate',job=i,pages=size,at_us=now()))
                for buf in chunk:
                    t0,t1=await asyncio.get_running_loop().run_in_executor(lane,reader,fd,offsets[i]+j,buf,digests)
                    records.append((t1-t0)/1000)
                    buffers[i].append(buf)
                    j+=1
                    log.append(dict(event='read_complete',job=i,end_page=j,at_us=now(),io_us=(t1-t0)/1000))
            ready[i].set()
        await asyncio.gather(*consumers)
    end=proc_reads()
    return dict(status='complete',starts_us=starts,stall_us=sum(s-j[2] for s,j in zip(starts,jobs)),
                logical_pages=len(records),logical_bytes=len(records)*PAGE_BYTES,peak_pages=peak,
                process_read_bytes=(end-phys if end is not None and phys is not None else None),
                wall_ms=now()/1000,events=log)


def run(directory,repeats):
    out=Path('results')
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryFile(dir=directory) as store:
        rng=random.Random(66190)
        hashes=[]
        for _ in range(80):
            buf=rng.randbytes(PAGE_BYTES)
            store.write(buf)
            hashes.append(hashlib.sha256(buf).digest())
        store.flush();fd=store.fileno();os.fsync(fd)
        buf=bytearray(PAGE_BYTES)
        stats=os.fstat(fd)
        measurements=[]
        for mode in ('cold_hint','warm'):
            for rep in range(3):
                indexes=list(range(80));random.Random(601+rep).shuffle(indexes)
                if mode=='cold_hint': os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
                else:
                    for idx in indexes: read_page(fd,idx,buf,hashes)
                phys=proc_reads();times=[]
                for idx in indexes:
                    t0,t1=read_page(fd,idx,buf,hashes);times.append((t1-t0)/1000)
                end=proc_reads()
                measurements.append(dict(mode=mode,rep=rep,logical_bytes=80*PAGE_BYTES,
                      process_read_bytes=(end-phys if end is not None and phys is not None else None),
                      io_page_us=sum(times)/len(times),latency_us=times))
        d=max(1,round(statistics.median(s['io_page_us'] for s in measurements if s['mode']=='cold_hint')))
        calibration=dict(page_bytes=PAGE_BYTES,baseline_page_us=d,logical_file_bytes=stats.st_size,
                 allocated_file_bytes=stats.st_blocks*512,storage='local filesystem; physical medium unverified',
                 measurements=measurements)
        (out/'io_calibration.json').write_text(json.dumps(calibration,indent=2))
        rows=[]
        for pressure,capacity,hot in [('critical',10,10),('tight',8,8)]:
            # Same trace shape as the proof example, scaled to the measured I/O clock.
            jobs=[(4,0,4*d,4*d),(4,0,8*d,d),(hot,hot,16*d,d)]
            for rep in range(repeats):
                configs=[(p,b) for p in ('D','E') for b in (1,4,0)]
                random.Random(17+rep).shuffle(configs)
                for name,b in configs:
                    plan=(fixed(jobs,capacity,range(3),d) if name=='D' else solve(jobs,capacity,d))
                    run=asyncio.run(execute(fd,hashes,jobs,capacity,plan,b,d,True))
                    rows.append(dict(pressure=pressure,rep=rep,policy=name,batch=b or 'whole',
                                     capacity=capacity,delta_us=d,keep=plan.keep,order=plan.order,**run))
        with (out/'disk.jsonl').open('w') as stream:
            for row in rows: stream.write(json.dumps(row)+'\n')
        print('page us',d,'runs',len(rows),'outcomes',{s:sum(r['status']==s for r in rows) for s in {r['status'] for r in rows}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path('.'))
    p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args()
    run(a.directory,a.repeats)
