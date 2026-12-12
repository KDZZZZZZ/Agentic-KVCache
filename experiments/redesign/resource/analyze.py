"""Verify P3a events and summarize resource replay beside the identical DES snapshot."""
import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def calibration_table(root):
    rows=[]
    for path in sorted(root.rglob('calibration.json')):
        cal=json.loads(path.read_text(encoding='utf-8'))
        cells=defaultdict(list)
        for sample in cal['samples']:
            cells[sample['mode'],sample['pages']].append(sample)
            assert abs(sample['effective_us']-sum(sample[k] for k in ('queue_us','get_us','delivery_us')))<.01
        for (mode,count),runs in sorted(cells.items()):
            read_counts=[r['process_read_bytes'] for r in runs]
            row=dict(mount=str(path.parent.relative_to(root)) if path.parent!=root else 'windows_e',
                     mode=mode,batch_pages=count,n=len(runs),logical_bytes_per_batch=count*cal['page_bytes'],
                     kernel_read_bytes_per_batch_median=statistics.median(read_counts) if all(x is not None for x in read_counts) else None)
            for key in ('effective_us','queue_us','get_us','delivery_us'):
                row['median_per_page_'+key]=statistics.median(r[key]/count for r in runs)
            rows.append(row)
    write_csv(root/'calibration_summary.csv',rows)


def analyze(root):
    calibration_table(root)
    manifest=json.loads((root/'run_manifest.json').read_text(encoding='utf-8'))
    cal=json.loads((root/'calibration.json').read_text(encoding='utf-8'))
    cases=[json.loads(line) for line in (root/'runs.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len({(r['pack'],r['tier'],r['policy'],r['repeat']) for r in cases})==len(cases)
    assert all(r['config_hash']==manifest['config_hash'] for r in cases)
    groups=defaultdict(list)
    by_time=[]
    for r in cases:
        if r['status']!='complete': continue
        resumes=[e for e in r['events'] if e['event']=='resume']
        assert len(resumes)==r['recoveries']==r['agents']
        assert sum(e['at']-e['due'] for e in resumes)==r['J_us']
        assert r['peak_pages']<=r['capacity']
        assert sum(x['pages'] for x in r['delivery_batches'])==r['read_pages']
        assert r['logical_read_bytes']==r['read_pages']*cal['page_bytes']
        groups[r['tier'],r['policy']].append(r)
        by_time.extend(dict(pack=r['pack'],tier=r['tier'],policy=r['policy'],repeat=r['repeat'],
                            batch_index=i,**s) for i,s in enumerate(r['delivery_batches']))
    summary=[]
    for (tier,policy),runs in sorted(groups.items()):
        reference={ (r['pack'],r['repeat']):r for r in groups[tier,'A'] }
        differences=[r['J_us']-reference[r['pack'],r['repeat']]['J_us'] for r in runs]
        summary.append(dict(tier=tier,policy=policy,conditions=len(runs),sum_J_us=sum(r['J_us'] for r in runs),
                            sum_des_J_us=sum(r['des_J_us'] for r in runs),
                            sum_read_pages=sum(r['read_pages'] for r in runs),sum_des_read_pages=sum(r['des_read_pages'] for r in runs),
                            actual_io_conditions=sum(r['read_pages']>0 for r in runs),
                            sum_difference_to_LRU_us=sum(differences),wins_vs_LRU=sum(d<0 for d in differences),
                            ties_vs_LRU=differences.count(0),losses_vs_LRU=sum(d>0 for d in differences)))
    write_csv(root/'paired_summary.csv',summary)
    if by_time: write_csv(root/'delivery_batches.csv',by_time)
    print(dict(cases=len(cases),status=dict(Counter(r['status'] for r in cases)),read_batches=len(by_time)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE/'results')
    analyze(parser.parse_args().root)
