"""Pre-specified synthetic factorial; an independent page-action oracle on every cell."""
import argparse
import itertools
import json
import math
import random
import statistics
from pathlib import Path
from time import perf_counter_ns

from run import decide, write_csv, write_json
from fixed_order import lru_retention
from scheduling_variants import PREFIX_STUDY
from check_policy import boundary_case
from oracle import oracle
from benchmark import replay

SEEDS = (17011, 27109, 37117)
METHODS = ('MDD-Base', 'Marginal', 'E', 'Ours')


def templates():
    for seed in SEEDS:
        rng = random.Random(seed)
        for index in range(8):
            while True:
                jobs, capacity, delta = boundary_case(rng)
                if capacity <= 3 and sum(j[0] for j in jobs) <= 7:
                    break
            # Return times of the staggered arm are all distinct, including
            # accidental ties in the source template.
            times = {}
            last = -1
            for i in sorted(range(len(jobs)), key=lambda j:(jobs[j][2], j)):
                last = max(jobs[i][2], last + 1)
                times[i] = last
            jobs = [(n, r, times[i], u) for i, (n, r, _, u) in enumerate(jobs)]
            yield seed, index, jobs, capacity, delta


def plan(jobs, cap, delta, method):
    decision = decide(method, jobs, cap, delta)
    keep = lru_retention(jobs, cap, decision.order, delta) if method == 'MDD-Base' else decision.keep
    return decision.order, keep


def run(destination):
    destination.mkdir(parents=True, exist_ok=True)
    counts = {'templates': 0, 'cells': 0}
    rows, comparisons = [], []
    variants = ('nominal', 'holding_x8', 'read_time_x8')
    for seed, index, prototype, tight, read_time in templates():
        counts['templates'] += 1
        for deadline, regime, memory in itertools.product(('staggered','common_short'), variants, ('tight','wide')):
            delta = read_time * (8 if regime == 'read_time_x8' else 1)
            jobs = [(n, r, w if deadline == 'staggered' else read_time,
                     u * (8 if regime == 'holding_x8' else 1)) for n, r, w, u in prototype]
            cap = tight if memory == 'tight' else sum(j[0] for j in jobs)
            optimum = oracle(jobs, cap, delta=delta)
            costs = {}
            cell = dict(seed=seed, template=index, deadline=deadline, regime=regime, memory=memory,
                        capacity=cap, delta=delta, jobs=json.dumps(jobs,separators=(',',':')), OPT=optimum)
            timing = {p:[] for p in METHODS}
            plans = {p:plan(jobs,cap,delta,p) for p in METHODS}
            for repeat in range(3):
                offset = (counts['cells']+repeat) % len(METHODS)
                for p in METHODS[offset:] + METHODS[:offset]:
                    start = perf_counter_ns()
                    current = plan(jobs,cap,delta,p)
                    timing[p].append((perf_counter_ns()-start)/1000)
                    assert current == plans[p]
            for p in METHODS:
                order, keep = plans[p]
                cost = replay(jobs,cap,order,keep,delta)
                assert cost >= optimum
                costs[p] = cost
                rows.append(dict(**cell, policy=p, J=cost, gap_to_OPT=cost-optimum,
                                 zero_certificate=optimum==0, order=json.dumps(order),
                                 keep=json.dumps(keep), plan_median_us=statistics.median(timing[p])))
            for p in METHODS[:-1]:
                comparisons.append(dict(**cell, control=p, ours_J=costs['Ours'],
                                        control_J=costs[p], delta_J=costs['Ours']-costs[p]))
            counts['cells'] += 1
    summary = []
    for attr in ('all','deadline','regime','memory','factorial'):
        groups = {}
        def key(r):
            if attr=='all':return 'all'
            if attr=='factorial':return '/'.join((r['deadline'],r['regime'],r['memory']))
            return r[attr]
        for row in rows:
            groups.setdefault((key(row),row['policy']),[]).append(row)
        for (stratum, p), group in groups.items():
            compare = [r for r in comparisons if key(r)==stratum and r['control']==p]
            times = sorted(r['plan_median_us'] for r in group)
            differences = [r['delta_J'] for r in compare]
            summary.append(dict(axis=attr, stratum=stratum, policy=p, conditions=len(group),
                                opt_hits=sum(r['J']==r['OPT'] for r in group),
                                sum_J_ticks=sum(r['J'] for r in group), sum_OPT_ticks=sum(r['OPT'] for r in group),
                                max_additive_gap_ticks=max(r['gap_to_OPT'] for r in group),
                                ours_wins=sum(x<0 for x in differences) if compare else '',
                                ours_ties=differences.count(0) if compare else '',
                                ours_losses=sum(x>0 for x in differences) if compare else '',
                                plan_median_us=statistics.median(times),
                                plan_p95_us=times[math.ceil(.95*len(times))-1]))
    assert counts=={'templates':24,'cells':288} and len(rows)==1152
    write_csv(destination/'runs.csv',rows)
    write_csv(destination/'pairs.csv',comparisons)
    write_csv(destination/'summary.csv',summary)
    write_json(destination/'manifest.json',dict(**counts, dataset='synthetic', seeds=SEEDS,
               generator=str(PREFIX_STUDY.name+'/check_policy.py:boundary_case'),
               filter='capacity <=3 and total pages <=7; first 8 qualifying from each seed',
               treatment='2 deadline patterns x 3 resource timing regimes x 2 capacities; initial residence held fixed',
               oracle='oracle.py:oracle; exhaustive initial retention and page actions; free recovery order',
               clock='waiting in synthetic ticks; plan time in wall-clock microseconds, single process',
               timing='one warm-up per method followed by three timing rounds with rotating policy order'))
    print('Verified 288 synthetic cells against the independent page oracle, 1152 policy results.',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args().out)
