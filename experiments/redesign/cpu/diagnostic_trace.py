"""Observe E and Ours on identical planner calls and compare executed event streams."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

# Windows worker processes inherit the archive path, which has a different run.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import ARCHIVE, HERE, decide, load_dataset, write_csv, write_json
from scheduling_variants import page
import simulator


OUT = HERE / 'results' / 'decision'
EVENTS = ('all','read_start','evict','resume','release','read_denied','read_complete','tool_wait')


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'))


def digest(x):
    return hashlib.sha256(x).hexdigest()


def first_missing(order, jobs):
    return next((i for i in order if jobs[i][0] > jobs[i][1]), None)


def plan_difference(jobs, cap, delta):
    plans = {p: decide(p, jobs, cap, delta) for p in ('E','Ours')}
    e, ours = plans['E'], plans['Ours']
    due = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    zero = page.fixed(jobs, cap, due, delta).cost==0
    if zero:
        assert e.order == ours.order == tuple(due) and e == ours
    fields = dict(snapshot_sha256=digest(compact([jobs,cap,delta]).encode()),
                  jobs=len(jobs), planning_pages=cap, root_zero=zero, any_missing=any(n>r for n,r,_,_ in jobs),
                  first_different=e.order[0]!=ours.order[0], order_different=e.order!=ours.order,
                  first_initially_missing_different=first_missing(e.order,jobs)!=first_missing(ours.order,jobs),
                  keep_different=e.keep!=ours.keep, decision_different=e!=ours,
                  E_order_if_different=compact(e.order) if e.order!=ours.order else '',
                  Ours_order_if_different=compact(ours.order) if e.order!=ours.order else '',
                  E_keep_if_different=compact(e.keep) if e.keep!=ours.keep else '',
                  Ours_keep_if_different=compact(ours.keep) if e.keep!=ours.keep else '')
    return plans, fields


def event_difference(meta, a, b):
    summaries, examples = [], []
    for kind in EVENTS:
        left = [compact(e) for e in a if kind=='all' or e['event']==kind]
        right = [compact(e) for e in b if kind=='all' or e['event']==kind]
        ca,cb = Counter(left),Counter(right)
        different_pos = sum(x!=y for x,y in itertools.zip_longest(left,right))
        summaries.append(dict(**meta, event=kind, E_events=len(left), ours_events=len(right),
                              sequence_differs=bool(different_pos), differing_positions=different_pos,
                              E_unmatched=sum((ca-cb).values()), ours_unmatched=sum((cb-ca).values()),
                              E_sha256=digest(compact(left).encode()), ours_sha256=digest(compact(right).encode())))
        if different_pos and kind=='all':
            for side, extra in [('E',ca-cb),('Ours',cb-ca)]:
                examples.extend(dict(**meta, side=side, timed_event=e, multiplicity=count)
                                for e,count in extra.items())
            if not examples:
                for x,y in zip(left,right):
                    if x!=y:
                        examples.extend(dict(**meta, side=label, timed_event=e, multiplicity='order only')
                                        for label,e in [('E',x),('Ours',y)])
                        break
    return summaries,examples


def observe(task):
    cell,sessions = task
    meta = cell['case']
    cache, events, rows = {}, {}, []
    for trajectory in ('E','Ours'):
        count = 0

        def observer(name, jobs, cap, delta):
            nonlocal count
            assert name==trajectory
            key = (tuple(jobs), cap, delta)
            if key not in cache:
                cache[key] = plan_difference(*key)
            plans,fields = cache[key]
            rows.append(dict(**meta, trajectory=trajectory, replan_index=count, **fields))
            count += 1
            return plans[name]

        with patch.object(simulator, 'decide', observer):
            result = simulator.simulate(sessions, meta['capacity_pages'], meta['page_us'], trajectory,
                                        profile='paired', mode='soft', batch=16, actions=True)
        events[trajectory] = result['events']
        baseline = cell['runs'][trajectory]
        for metric in ('J_us','sum_jct_us','replans','read_pages','evicted_pages','capacity_refusals','recoveries'):
            assert result[metric]==baseline[metric], (meta, trajectory, metric)
        assert count==result['replans']
    event_rows, differences = event_difference(meta, events['E'], events['Ours'])
    hashes = {p:[r['snapshot_sha256'] for r in rows if r['trajectory']==p] for p in ('E','Ours')}
    alignment = dict(**meta, E_calls=len(hashes['E']), ours_calls=len(hashes['Ours']),
                     identical_ordered_planner_inputs=hashes['E']==hashes['Ours'],
                     mismatched_or_unpaired_calls=sum(x!=y for x,y in itertools.zip_longest(hashes['E'],hashes['Ours'])))
    return rows,event_rows,differences,alignment


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        strata=['all','root_zero='+str(r['root_zero'])]
        if r['jobs']>=2:
            strata.append('at_least_two')
            if not r['root_zero']:
                strata.append('multi_root_nonzero')
        for item in strata:
            groups[r['dataset'], r['trajectory'], item].append(r)
    result = []
    for (dataset,traj,stratum),group in groups.items():
        f = dict(dataset=dataset, trajectory=traj, stratum=stratum, calls=len(group),
                 distinct_planner_input_hashes=len({r['snapshot_sha256'] for r in group}),
                 root_zero=sum(r['root_zero'] for r in group))
        for metric in ('first_different','order_different','first_initially_missing_different','keep_different','decision_different'):
            changes = sum(r[metric] for r in group)
            f[metric] = changes
            f[metric+'_rate'] = changes/len(group)
        result.append(f)
    return result


def main(workers):
    OUT.mkdir(exist_ok=True)
    tasks,hashes = [],{}
    for name in ('lmcache','freeinference','tracelab'):
        source = HERE.parent/'data'/(name+'.json.gz')
        root = HERE/'results'/name
        manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        hashes[name] = digest(source.read_bytes())
        assert hashes[name] == manifest['dataset_sha256']
        for p in (HERE/'run.py', HERE/'scheduling_variants.py', HERE.parents[1]/'prefix-study'/'prefix_solver.py',
                  ARCHIVE/'policies.py', ARCHIVE/'paper_policies.py', ARCHIVE/'simulator.py', ARCHIVE/'page.py'):
            assert digest(p.read_bytes()) == manifest['source_sha256'][p.name]
        _,packs = load_dataset(source)
        for p in sorted((root/'cells').glob('*.json')):
            cell = json.loads(p.read_text(encoding='utf-8'))
            meta = cell['case']
            tasks.append((cell,packs[meta['pack']][:meta['concurrency']]))
    assert len(tasks)==122
    traces,all_events,stream_differences,alignments=[],[],[],[]
    with ProcessPoolExecutor(workers) as pool:
        for row,events,examples,alignment in pool.map(observe,tasks):
            traces.extend(row)
            all_events.extend(events)
            stream_differences.extend(examples)
            alignments.append(alignment)
    path=OUT/'trace_decisions.csv.gz'
    tmp=path.with_suffix('.gz.tmp')
    with gzip.open(tmp,'wt',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=traces[0])
        writer.writeheader()
        writer.writerows(traces)
    tmp.replace(path)
    write_csv(OUT/'trace_summary.csv',summary(traces))
    write_csv(OUT/'trace_path_alignment.csv',alignments)
    write_csv(OUT/'trace_events.csv',all_events)
    if stream_differences:
        write_csv(OUT/'trace_mismatches.csv',stream_differences)
    groups = defaultdict(list)
    for r in all_events:
        groups[r['dataset'],r['event']].append(r)
    rollup = []
    for (dataset,kind),group in groups.items():
        record = dict(dataset=dataset, event=kind, cases=len(group))
        for field in ('sequence_differs','E_events','ours_events','differing_positions','E_unmatched','ours_unmatched'):
            record[field]=sum(r[field] for r in group)
        rollup.append(record)
    write_csv(OUT/'trace_event_summary.csv',rollup)
    write_json(OUT/'trace_manifest.json',dict(cases=len(tasks), trajectory_calls=len(traces),dataset_sha256=hashes,
               frozen_checked_metrics=['J_us','sum_jct_us','replans','read_pages','evicted_pages','capacity_refusals','recoveries'],
               observer_sha256=digest(Path(__file__).read_bytes()),
               protocol_sha256=digest((HERE/'diagnostic_protocol.md').read_bytes()),
               command=f'python -B experiments/redesign/cpu/diagnostic_trace.py --workers {workers}'))
    print(f'{len(tasks)} conditions, {len(traces)} trajectory calls; frozen totals match.',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3)
    main(cli.parse_args().workers)
