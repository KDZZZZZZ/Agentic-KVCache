"""Re-evaluate every frozen LMCache snapshot with missing pages and certified zero wait."""
import argparse
import json
import os
from pathlib import Path

from run import ARCHIVE, write_csv, write_json
from e2 import calibrate, load, one_snapshot, shape
from page import fixed
from simulator import simulate


def run(destination):
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    os.chdir(ARCHIVE)
    packs = load()
    caps, estimates = calibrate(packs['cal'])
    baseline = json.loads(Path('results/hicache_calibration.json').read_text())['baseline_page_us']
    rows = []
    examined = 0
    for name in ('test1', 'test2', 'test3'):
        for count in (8, 12, 16, 20):
            seq = shape(packs[name][:count], estimates)
            for cap in caps.values():
                for speed in (.5, 1, 2):
                    delta = round(baseline/speed)
                    for turn in range(6):
                        examined += 1
                        snapshot, jobs, hot = one_snapshot(seq, turn, cap)
                        if all(n == r for n,r,w,u in jobs):
                            continue
                        order = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
                        if fixed(jobs, cap, order, delta).cost:
                            continue
                        opts = dict(traces=snapshot, capacity=cap, delta=delta, initial=hot)
                        ideal = simulate(**opts, policy='Ours', profile='paired', mode='force', batch=1)
                        old = simulate(**opts, policy='E', profile='archive', mode='soft', batch=16)
                        final = simulate(**opts, policy='Ours', profile='paired', mode='soft', batch=16)
                        rows.append(dict(pack=name, concurrency=count, capacity_pages=cap, page_us=delta,
                                         turn=turn, ideal_J_us=ideal['J_us'], engine_J_us=final['J_us'],
                                         archive_J_us=old['J_us'], engine_reads=final['read_pages'],
                                         engine_refusals=final['capacity_refusals']))
    stats = dict(scanned=examined, certified_zero_with_missing=len(rows),
                 ideal_zero=sum(r['ideal_J_us']==0 for r in rows),
                 engine_zero=sum(r['engine_J_us']==0 for r in rows),
                 archive_zero=sum(r['archive_J_us']==0 for r in rows))
    assert stats['scanned']==648 and len(rows)==stats['ideal_zero']==136 and stats['archive_zero']==58, stats
    write_csv(destination/'zero_snapshots.csv',rows)
    write_json(destination/'zero_summary.json',stats)
    print(json.dumps(stats))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    run(parser.parse_args().out)
