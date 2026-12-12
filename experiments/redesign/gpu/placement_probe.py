"""Exercise two genuinely competing native prefixes at and inside a radix edge."""
import asyncio

from gpu_replay import extent
from policies import decide


async def competition(engine, budget):
    page=engine.page
    stem=f"p3b-partial-{budget}"
    a,b=stem+'-A',stem+'-B'
    ids_a=[1307]*1024
    ids_b=[1321]*1024
    reservations=[]
    partial=None
    staging=None
    evidence=dict(effective_capacity_pages=budget,physical_capacity_pages=engine.capacity)
    try:
        # Set up a host A and a file B before restricting the host budget.
        # Otherwise the background writes alone can evict both test prefixes.
        for sid,ids in ((b,ids_b),(a,ids_a)):
            await engine.generate(sid,ids,1)
            for _ in range(30):
                _,host=await engine.coverage(sid,ids)
                if extent(host)==len(ids):break
                await asyncio.sleep(.05)
            else:
                raise RuntimeError(f"Host prefix was not written for {sid}")
        full=stem+'-initial-A'
        if not await engine.action('pin',a,ids_a,mode='acquire',claim_id=full,revision=1,ttl_seconds=240):
            raise RuntimeError("Could not retain A while preparing background pages")
        staging=(a,ids_a,full)
        # Make the finite two-prefix budget physical. Each background claim
        # is a different private prefix whose whole native edge is resident.
        remainder=engine.capacity-budget
        while remainder:
            k=len(reservations)
            amount=min(28,remainder)
            sid=stem+f'-reservation-{k}'
            ids=[1400+k]*(amount*page)
            await engine.generate(sid,ids,1)
            for _ in range(30):
                _,host=await engine.coverage(sid,ids)
                if extent(host)==len(ids):break
                await asyncio.sleep(.05)
            claim=stem+f'-reserve-{k}'
            if not await engine.action('pin',sid,ids,mode='acquire',claim_id=claim,revision=1,ttl_seconds=240):
                raise RuntimeError(f'Could not reserve {amount} background host pages')
            reservations.append((sid,ids,claim))
            remainder-=amount
        for k in range(5):
            ga,_=await engine.coverage(a,ids_a)
            gb,_=await engine.coverage(b,ids_b)
            if not extent(ga) and not extent(gb):break
            await engine.generate(stem+f'-churn-{k}',[1500+k]*1856,1)
        else:
            raise RuntimeError('Competing prefixes remained GPU-resident')
        _,hb=await engine.coverage(b,ids_b)
        if extent(hb):await engine.action('demote',b,ids_b)
        if not await engine.action('pin',a,ids_a,mode='release',claim_id=full,revision=2):
            raise RuntimeError("Could not clear the setup claim on A")
        staging=None
        evidence["setup_pin_released"]=True
        _,ha=await engine.coverage(a,ids_a)
        _,hb=await engine.coverage(b,ids_b)
        if (extent(ha),extent(hb))!=(1024,0):
            raise RuntimeError(f'Expected host prefix extents (1024,0), obtained {(extent(ha),extent(hb))}')
        jobs=[(16,16,100000,1000),(16,0,0,1000)]
        plan=decide('Ours',jobs,budget,1000)
        k=plan.keep[0]
        if not 0<k<16 or plan.order[0]!=1:
            raise RuntimeError('Joint plan did not require partial retention and B-first service')
        end=k*page
        raw=await engine.request('/v1/kv/capabilities')
        evidence.update(jobs=jobs,page_us=1000,order=plan.order,keep=plan.keep,
                        reserved_background_pages=sum(len(ids)//page for _,ids,_ in reservations),
                        initial_free_pages=raw['experiment_pool']['host_free_tokens']//page,
                        initial_host_A=ha,initial_host_B=hb,short_pin_end=end,
                        existing_radix_endpoint=any(y==end for _,y in ha))
        claim=stem+'-partial'
        pinned=await engine.action('pin',a,ids_a[:end],mode='acquire',claim_id=claim,revision=1,ttl_seconds=60)
        evidence['short_pin_completed']=pinned
        if pinned:
            partial=(a,ids_a[:end],claim)
            evidence['demote_protected_prefix_completed']=await engine.action('demote',a,ids_a[:end])
            evidence['partial_demote_full_A_completed']=await engine.action('demote',a,ids_a,allow_partial=True)
        _,after=await engine.coverage(a,ids_a)
        evidence['host_A_before_competing_read']=after
        evidence['competing_B_prefetch_completed']=await engine.action('prefetch',b,ids_b)
        _,aa=await engine.coverage(a,ids_a)
        _,bb=await engine.coverage(b,ids_b)
        evidence.update(host_A_after_competing_read=aa,host_B_after_competing_read=bb)
        if partial:
            evidence['short_pin_released']=await engine.action('pin',a,ids_a[:end],mode='release',claim_id=claim,revision=2)
            if evidence['short_pin_released']:partial=None
        if extent(bb)<len(ids_b):
            evidence['B_prefetch_after_short_release']=await engine.action('prefetch',b,ids_b)
        _,bb=await engine.coverage(b,ids_b)
        evidence['host_B_after_release']=bb
        evidence['fixture_ready']=True
    except RuntimeError as exc:
        evidence.update(fixture_ready=False,error=str(exc))
    finally:
        if staging:reservations.append(staging)
        if partial:reservations.append(partial)
        for sid,ids,claim in reversed(reservations):
            await engine.action('pin',sid,ids,mode='release',claim_id=claim,revision=2)
        engine.emit('placement_competition',**evidence)
    return evidence.get('fixture_ready',False)


async def run(engine):
    ready=[]
    for budget in (24,20):
        ready.append(await competition(engine,budget))
    if not all(ready):
        raise RuntimeError('A two-prefix competition fixture did not reach its target state; inspect the raw events')
