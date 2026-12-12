"""Supplement after the primary audit: independently verify every published action value."""
import csv
import gzip
import itertools
import json

from diagnostic_prefix import LABELS, OUTPUT, SOURCE, checksum, encode
from oracle import oracle
from run import write_json


def main():
    rows_path = OUTPUT/'prefixes.csv.gz'
    with gzip.open(rows_path, 'rt', newline='', encoding='utf-8') as f:
        reported = {(int(r['case_index']), tuple(json.loads(r['prefix']))):r for r in csv.DictReader(f)}
    with SOURCE.open(encoding='utf-8', newline='') as f:
        source = [r for r in csv.DictReader(f) if r['policy']=='Ours']
    output = OUTPUT/'all_order_oracle.csv.gz'
    temporary = output.with_suffix('.gz.tmp')
    checks = dict(cases=0, full_orders=0, prefix_values=0, action_values=0)
    with gzip.open(temporary,'wt',newline='',encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(('case_index',*LABELS,'order','independent_minimum_J'))
        for case,r in enumerate(source):
            jobs = tuple(map(tuple,json.loads(r['jobs'])))
            m,delta = int(r['capacity']),int(r['delta'])
            ids = tuple(range(len(jobs)))
            costs = {}
            for p in itertools.permutations(ids):
                costs[p] = oracle(jobs,m,order=p,delta=delta)
                writer.writerow((case,*(r[k] for k in LABELS),encode(p),costs[p]))
            assert min(costs.values()) == int(r['OPT'])
            for length in range(len(jobs)-1):
                for prefix in itertools.permutations(ids,length):
                    recorded = reported[case,prefix]
                    sub = [jobs[i] for i in prefix]
                    base = oracle(sub,m,order=range(length),delta=delta)
                    assert base == int(recorded['prefix_F'])
                    qs = json.loads(recorded['Q_by_job'])
                    for candidate in qs:
                        child = (*prefix,int(candidate))
                        constrained = min(v for p,v in costs.items() if p[:len(child)]==child)
                        assert constrained-base == qs[candidate]
                    checks['prefix_values'] += 1
                    checks['action_values'] += len(qs)
            checks['full_orders'] += len(costs)
            checks['cases'] += 1
    assert checks == dict(cases=288,full_orders=6912,prefix_values=4896,action_values=11520)
    temporary.replace(output)
    write_json(OUTPUT/'all_order_manifest.json',dict(**checks,
               method='post-hoc supplemental check of every full order and restricted-prefix base using oracle.py only',
               frozen_source_sha256=checksum(SOURCE), audited_prefixes_sha256=checksum(rows_path),
               command='python -B experiments/redesign/cpu/diagnostic_verify.py'))
    print('All 11,520 action values independently verified by the page-action oracle.',flush=True)


if __name__=='__main__':
    main()
