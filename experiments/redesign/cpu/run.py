"""Paired closed-loop policy comparisons and fixed-order retention controls."""
import argparse
import csv
import gzip
import hashlib
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / 'kv-replay' / 'kv_experiments'
if str(ARCHIVE) not in sys.path:
    sys.path.insert(0, str(ARCHIVE))

from fixed_order import paired_retention
from policies import decide
from simulator import Turn, simulate, warm

PRIMARY = ('A', 'MDD-Base', 'TripleKV-Oracle', 'Nalar', 'CacheWise', 'RR-Evict',
           'TokenCake', 'Continuum', 'MIA-style', 'Ours')
POLICIES = PRIMARY + ('MDD-Exact', 'Marginal', 'E')
COMPARISONS = tuple(('Ours', other) for other in PRIMARY if other != 'Ours') + (
    ('MDD-Exact', 'MDD-Base'), ('Marginal', 'MDD-Exact'), ('Ours', 'Marginal'), ('Ours', 'E'))
CAPACITY = (0.5, 1, 1.5, 2, 3)
CONCURRENCY = (8, 16, 32, 64)


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as out:
        if rows:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    tmp.replace(path)


def load_dataset(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        doc = json.load(stream)
    containers = doc.get('sets', doc.get('packs'))
    if not containers or 'cal' not in containers:
        raise ValueError('a calibration split and named test splits are required')
    known = set()
    result = {}
    for name, pack in containers.items():
        sessions = []
        for session in pack:
            sid = session['session_id']
            if sid in known:
                raise ValueError(f'duplicate session id {sid!r}')
            known.add(sid)
            seq = []
            for record in session['records']:
                fields = [record[key] for key in ('n_pages', 'gap_us', 'u_hat_us', 'use_us')]
                if any(type(x) is not int or x < 0 for x in fields) or fields[0] == 0:
                    raise ValueError(f'invalid integer pages/time in {sid!r}')
                seq.append(Turn(*fields))
            if not seq:
                raise ValueError(f'empty session {sid!r}')
            sessions.append(seq)
        result[name] = sessions
    if type(doc['baseline_page_us']) is not int or doc['baseline_page_us'] <= 0:
        raise ValueError('baseline_page_us must be a positive integer')
    return doc, result


def calibrated_capacity(cal, count):
    # Sum the same number of distinct calibration sessions at each round.
    # If more are available, use disjoint complete groups at this concurrency.
    measurements = []
    for start in range(0, len(cal) - count + 1, count):
        group = cal[start:start + count]
        measurements.extend(sum(turn.pages for turn in simultaneous) for simultaneous in zip(*group))
    return statistics.median(measurements) if measurements else None


def cell_key(pack, count, cap_mult, speed):
    return f'{pack}__n{count}__c{cap_mult:g}__b{speed:g}'


def execute(task):
    key, meta, sequences, destination = task
    capacity, delta = meta['capacity_pages'], meta['page_us']
    runs = {}
    # Import each implementation before timing the real replay.
    for policy in POLICIES:
        decide(policy, [(1,0,0,1)], 1, 1)
    for policy in POLICIES:
        out = simulate(sequences, capacity, delta, policy, batch=16, mode='soft', profile='paired')
        out.pop('events')
        out['throughput_resumes_per_s'] = (1_000_000 * out['recoveries'] / out['makespan_us']
                                           if out['makespan_us'] else None)
        runs[policy] = out
    snapshots = []
    for turn, simultaneous in enumerate(zip(*sequences)):
        pages = [x.pages for x in simultaneous]
        hot = warm(pages, capacity)
        jobs = [(t.pages, r, t.gap, t.estimate) for t, r in zip(simultaneous, hot)]
        order = decide('MDD-Base', jobs, capacity, delta).order
        same_order = paired_retention(jobs, capacity, order, delta)
        exact = decide('MDD-Exact', jobs, capacity, delta)
        if order != exact.order:
            raise AssertionError('retention comparison changed the order')
        snapshots.append(dict(turn=turn, **same_order))
    write_json(destination / 'cells' / (key + '.json'),
               dict(case=meta, runs=runs, fixed_order=snapshots))
    return key


def read_cells(destination, keys):
    for key in keys:
        with (destination / 'cells' / (key + '.json')).open(encoding='utf-8') as stream:
            yield json.load(stream)


def summarize(destination, keys):
    rows, snapshots, pairs = [], [], []
    for cell in read_cells(destination, keys):
        meta, runs = cell['case'], cell['runs']
        rows.extend(dict(**meta, policy=p, main_label={'A':'LRU','MDD-Base':'MDD'}.get(p,p),
                         **result) for p, result in runs.items())
        snapshots.extend(dict(**meta, **result) for result in cell['fixed_order'])
        for subject, control in COMPARISONS:
            own, base = runs[subject], runs[control]
            pairs.append(dict(**meta, subject=subject, control=control,
                              subject_J_us=own['J_us'], control_J_us=base['J_us'],
                              delta_J_us=own['J_us'] - base['J_us'],
                              delta_p95_us=own['p95_us'] - base['p95_us'],
                              delta_sum_jct_us=own['sum_jct_us'] - base['sum_jct_us'],
                              delta_reads=own['read_pages'] - base['read_pages']))
    groups = {}
    for r in pairs:
        for level in ('all', 'pack=' + r['pack'], f"n={r['concurrency']}",
                      f"capacity={r['capacity_multiple']:g}", f"speed={r['speed_multiple']:g}"):
            groups.setdefault((r['dataset'], level, r['subject'], r['control']), []).append(r)
    summaries = []
    for (dataset, level, subject, control), values in groups.items():
        differences = [r['delta_J_us'] for r in values]
        base = sum(r['control_J_us'] for r in values)
        summaries.append(dict(dataset=dataset, stratum=level, subject=subject, control=control,
                               conditions=len(values), wins=sum(d < 0 for d in differences),
                               ties=differences.count(0), losses=sum(d > 0 for d in differences),
                               sum_subject_J_us=sum(r['subject_J_us'] for r in values),
                               sum_control_J_us=base, reduction_fraction=-sum(differences)/base if base else '',
                               median_paired_delta_J_us=statistics.median(differences)))
    write_csv(destination / 'runs.csv', rows)
    write_csv(destination / 'paired.csv', pairs)
    write_csv(destination / 'summary.csv', summaries)
    write_csv(destination / 'fixed_order.csv', snapshots)


def run(args):
    doc, packs = load_dataset(args.data)
    destination = args.out.resolve()
    (destination / 'cells').mkdir(parents=True, exist_ok=True)
    count_grid = (8,) if args.smoke else CONCURRENCY
    resource_grid = (1,) if args.smoke else CAPACITY
    sources = [Path(__file__), HERE/'fixed_order.py', HERE/'scheduling_variants.py',
               HERE.parents[1]/'prefix-study'/'prefix_solver.py',
               *[ARCHIVE/name for name in ('simulator.py','policies.py','paper_policies.py','page.py')]]
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = dict(dataset=doc['dataset'], basis=doc.get('basis'), unit=doc.get('unit'),
                    page_tokens=doc.get('page_tokens'), baseline_page_us=doc['baseline_page_us'],
                    dataset_sha256=digest(args.data), source_sha256={p.name:digest(p) for p in sources},
                    splits={p:len(s) for p,s in packs.items()}, policies=POLICIES,
                    concurrency=count_grid, capacity_multiples=resource_grid,
                    bandwidth_slice='0.5x, 1x, 2x at N=16 and capacity=1x', batch=16,
                    execution='paired; soft retention; one serial read lane; known next gap',
                    capacity_reference='median per-round sum of N distinct calibration sessions; complete disjoint groups',
                    timing_python=sys.version.split()[0], timing_workers=args.workers)
    record = destination / 'manifest.json'
    if record.exists() and json.loads(record.read_text(encoding='utf-8')) != json.loads(json.dumps(manifest)):
        raise ValueError(f'manifest changed; use a different output directory: {destination}')
    write_json(record, manifest)
    jobs, skips, keys = [], [], []
    for pack, all_sessions in packs.items():
        if pack == 'cal':
            continue
        for count in count_grid:
            reference = calibrated_capacity(packs['cal'], count)
            sequences = all_sessions[:count]
            for multiple in resource_grid:
                speeds = (.5, 1, 2) if not args.smoke and count == 16 and multiple == 1 else (1,)
                for speed in speeds:
                    cap = max(1, round(reference * multiple)) if reference is not None else 0
                    delta = max(1, round(doc['baseline_page_us'] / speed))
                    key = cell_key(pack, count, multiple, speed)
                    meta = dict(dataset=doc['dataset'], pack=pack, concurrency=count,
                                capacity_multiple=multiple, capacity_pages=cap, speed_multiple=speed, page_us=delta)
                    reason = None
                    if len(sequences) < count:
                        reason = 'insufficient distinct test sessions'
                    elif reference is None:
                        reason = 'insufficient distinct calibration sessions'
                    elif max(t.pages for s in sequences for t in s) > cap:
                        reason = 'at least one request exceeds this capacity'
                    if reason:
                        skips.append(dict(**meta, reason=reason))
                        continue
                    keys.append(key)
                    if not (destination/'cells'/(key+'.json')).exists():
                        jobs.append((key, meta, sequences, destination))
    write_csv(destination/'skipped.csv', skips)
    print(f'{doc["dataset"]}: {len(jobs)} new of {len(keys)} eligible cells, {len(skips)} omitted', flush=True)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(execute, jobs, chunksize=1):
                print(result, flush=True)
    else:
        for task in jobs:
            print(execute(task), flush=True)
    summarize(destination, keys)
    print(f'Wrote {destination}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    run(parser.parse_args())
