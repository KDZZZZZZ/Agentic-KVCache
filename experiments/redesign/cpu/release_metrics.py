"""Recover per-turn release times by rerunning the frozen CPU matrix unchanged."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Spawned Windows children inherit the archive path, which also has a run.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import HERE, load_dataset, simulate, write_csv


def observe(task):
    cell, sessions, identifiers = task
    meta = cell['case']
    events = {}
    for policy, expected in cell['runs'].items():
        out = simulate(sessions, meta['capacity_pages'], meta['page_us'], policy,
                       profile='paired', mode='soft', batch=16, actions=True)
        assert out['J_us'] == expected['J_us']
        turns = {}
        for e in out['events']:
            key = e['i'], e['turn']
            if e['event'] == 'resume':
                turns[key] = (e['due'], e['at'])
            elif e['event'] == 'release':
                turns[key] = (*turns[key], e['at'], e['pages'])
        assert len(turns) == expected['recoveries']
        assert sum(resume-due for due,resume,end,pages in turns.values()) == expected['J_us']
        events[policy] = turns
    details, stats = [], []
    for policy, turns in events.items():
        offsets, differences, weighted, released = [], [], 0, 0
        for (i,turn), (due,start,end,pages) in sorted(turns.items()):
            assert due <= start <= end and end-start == sessions[i][turn].use
            own_time = events['Ours'][i,turn][2]
            difference = own_time-end
            details.append(dict(**meta, policy=policy, session_id=identifiers[i], turn=turn,
                                due_us=due, resume_us=start, end_use_us=end, unlocked_pages=pages,
                                ours_minus_this_end_use_us=difference))
            offsets.append(end-due)
            differences.append(difference)
            weighted += end*pages
            released += pages
        stats.append(dict(**meta, policy=policy, recoveries=len(turns),
                          first_end_use_us=min(v[2] for v in turns.values()),
                          last_end_use_us=max(v[2] for v in turns.values()),
                          unlocked_page_turns=released, page_weighted_mean_end_use_us=weighted/released,
                          p95_tool_return_to_end_use_us=sorted(offsets)[math.ceil(.95*len(offsets))-1],
                          ours_earlier_unlock=sum(d<0 for d in differences),
                          same_unlock=differences.count(0), ours_later_unlock=sum(d>0 for d in differences)))
    return details,stats


def run(name, workers):
    root = HERE/'results'/name
    source = HERE.parent/'data'/(name+'.json.gz')
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest['dataset_sha256']
    data, packs = load_dataset(source)
    groups = data.get('sets', data.get('packs'))
    tasks = []
    for path in sorted((root/'cells').glob('*.json')):
        cell = json.loads(path.read_text(encoding='utf-8'))
        pack, n = cell['case']['pack'], cell['case']['concurrency']
        ids = [r['session_id'] for r in groups[pack][:n]]
        tasks.append((cell,packs[pack][:n],ids))
    temp = root/'release_turns.csv.gz.tmp'
    summary = []
    with ProcessPoolExecutor(workers) as pool, gzip.open(temp,'wt',encoding='utf-8',newline='') as output:
        writer = None
        for rows,stats in pool.map(observe,tasks):
            if writer is None:
                writer=csv.DictWriter(output,fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            summary.extend(stats)
    temp.replace(root/'release_turns.csv.gz')
    write_csv(root/'release_summary.csv',summary)
    print(name,len(tasks),'cases',sum(row['recoveries'] for row in summary),'per-turn uses verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets',nargs='+',choices=('lmcache','freeinference','tracelab'))
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    for dataset in args.datasets:
        run(dataset,args.workers)
