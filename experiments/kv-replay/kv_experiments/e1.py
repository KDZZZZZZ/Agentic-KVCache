"""Reproduce exact-oracle checks, resource boundaries and scheduler scaling."""
import argparse
import csv
import json
import random
import statistics
from fractions import Fraction
from math import inf
from pathlib import Path
from time import perf_counter_ns
from benchmark import replay as independent_replay
from frontier import capacity_floor, maximum_page_time, minimum_capacity
from oracle import oracle
from page import fixed, lower_bound, order_steps, replay, solve


def write_csv(path, rows):
    with Path(path).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def at_rate(jobs, capacity, delta, order=None):
    d = Fraction(delta)
    scaled = [(n,r,w*d.denominator,u*d.denominator) for n,r,w,u in jobs]
    return Fraction(oracle(scaled,capacity,order,d.numerator),d.denominator)


def instance(i, rng):
    count = 2 + i % 5
    sizes = [1]*count
    target = rng.randint(count, min(8, 4*count))
    for _ in range(target-count):
        sizes[rng.choice([j for j in range(count) if sizes[j] < 4])] += 1
    m = rng.randint(max(sizes), sum(sizes))
    d = rng.randint(1,4)
    left = m
    jobs = []
    for n in sizes:
        r = 0 if i%7 == 0 else rng.randint(0,min(n,left))
        left -= r
        w = 3*d if i%7 == 1 else rng.randint(0,8*d)
        u = 0 if i%11 == 0 else rng.randint(0,5*d)
        jobs.append((n,r,w,u))
    rng.shuffle(jobs)
    return jobs,m,d


def validate(i, rng):
    jobs,m,d = instance(i,rng)
    order = rng.sample(range(len(jobs)),len(jobs))
    p = fixed(jobs,m,order,d)
    ordered = oracle(jobs,m,order,d)
    assert p.cost == ordered and p.L <= p.U+1
    assert sum(0<k<r for k,(_,r,_,_) in zip(p.keep,jobs)) <= 1
    optimal = oracle(jobs,m,delta=d)
    free = solve(jobs,m,d)
    cost = independent_replay(jobs,m,free.order,free.keep,d)
    edd = fixed(jobs,m,sorted(order,key=lambda j: jobs[j][2]),d)
    lb = lower_bound(jobs,m,d)
    assert lb <= optimal <= cost == replay(jobs,m,free.order,free.keep,d)[0]
    assert (optimal == 0) == (edd.cost == 0) == (cost == 0)
    floor = capacity_floor(jobs)
    mc = minimum_capacity(jobs,d)
    if mc is None:
        assert oracle(jobs,sum(n for n,*_ in jobs),delta=d) > 0
    else:
        for size in (mc-1,mc,mc+1):
            if size >= floor:
                assert (oracle(jobs,size,delta=d)==0) == (size>=mc)
    mt = maximum_page_time(jobs,m)
    total = sum(n for n,*_ in jobs)
    if mt == inf:
        assert at_rate(jobs,m,10**6) == 0
    elif mt is None:
        assert at_rate(jobs,m,Fraction(1,total+1)) > 0
    else:
        eps = min(mt/2, Fraction(1,2*total**2))
        for rate in (mt-eps,mt,mt+eps):
            assert (at_rate(jobs,m,rate) == 0) == (rate <= mt)
    return dict(case=i,jobs=json.dumps(jobs),capacity=m,page_ms=d,order=json.dumps(order),
                fixed_ms=ordered,optimal_ms=optimal,free_ms=cost,lower_ms=lb,
                edd_ms=independent_replay(jobs,m,edd.order,edd.keep,d),extra_ms=cost-optimal,
                rel_gap=(cost-optimal)/optimal if optimal else "",L=p.L,U=p.U,K=p.K,
                min_capacity=mc if mc is not None else "infeasible",
                predecessor=("illegal_initial" if mc==floor else "infeasible"),
                max_page_ms=str(mt) if mt is not None else "no_finite_bandwidth",
                min_bandwidth_pages_per_ms=("0" if mt==inf else str(1/mt) if mt else "infinite_required"))


def timing():
    rows = []
    for axis,points in [('requests',[(n,64) for n in (8,16,32,64,128,256,512)]),
                        ('pages',[(32,p) for p in (16,64,256,1024,4096)])]:
        for n,p in points:
            rng = random.Random(681)
            jobs = [(p,rng.randint(0,p//4),rng.randint(0,p),rng.randint(1,2*p)) for _ in range(n)]
            m = max(p,sum(j[1] for j in jobs))
            edd = sorted(range(n),key=lambda i: jobs[i][2])
            for method,op in [('first_choice_including_setup',lambda:next(order_steps(jobs,m))),
                              ('whole_candidate_order',lambda:tuple(order_steps(jobs,m))),
                              ('fixed_retention',lambda:fixed(jobs,m,edd)),('full_solve',lambda:solve(jobs,m))]:
                op()
                samples = []
                for _ in range(5):
                    start = perf_counter_ns()
                    op()
                    samples.append((perf_counter_ns()-start)/1e6)
                rows.append(dict(axis=axis,requests=n,pages_per_request=p,method=method,
                                 median_ms=statistics.median(samples),samples_ms=json.dumps(samples)))
    return rows


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=20261210)
    parser.add_argument('--timing',action='store_true')
    args=parser.parse_args()
    out=Path('results')
    out.mkdir(exist_ok=True)
    if args.timing:
        write_csv(out/'timing.csv',timing())
    else:
        rng=random.Random(args.seed)
        rows=[validate(i,rng) for i in range(args.cases)]
        write_csv(out/'e1.csv',rows)
        print(len(rows),'oracle and frontier checks passed', flush=True)
