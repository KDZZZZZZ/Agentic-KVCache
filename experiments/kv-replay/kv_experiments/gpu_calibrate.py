"""Freeze formal GPU timing inputs from one completed native calibration trial."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from e2 import bucket


def request_ownership(events):
    """Sum disjoint KV-row ownership intervals; extend chunks may revisit a held row."""
    opened = {}
    durations = defaultdict(int)
    incomplete = set()
    for event in sorted(events, key=lambda item: item['at_ns']):
        kind = event['event']
        rid = event.get('rid')
        if kind == 'request_kv_bound':
            opened.setdefault(rid, event['at_ns'])
        elif kind == 'request_kv_released':
            start = opened.pop(rid, None)
            if start is None:
                incomplete.add(rid)
            else:
                durations[rid] += event['at_ns'] - start
    return {rid: ns // 1000 for rid, ns in durations.items()
            if rid not in opened and rid not in incomplete}


def freeze(runs, baseline, storage):
    target = None
    for path in sorted(runs.glob('*/attempt-*/status.json')):
        status = json.loads(path.read_text())
        cfg = status['row']
        if (status['status'] == 'finished' and cfg['phase'] == 'pilot'
                and cfg['policy'] == 'A' and cfg['pack'] == 'cal'):
            target = (cfg, path.parent)
    if target is None:
        raise ValueError('A completed native HiCache pilot on the calibration pack is required')
    cfg, folder = target
    traces = [json.loads(line) for line in (folder/'client.jsonl').read_text().splitlines()]
    io = [json.loads(line) for line in (folder/'engine-io.jsonl').read_text().splitlines()]
    lengths = request_ownership(io)
    pool = next(e['pool'] for e in traces if e['event'] == 'discovery')
    if storage['page_bytes'] != pool['page_bytes'] or storage['baseline_page_us'] <= 0:
        raise ValueError('Target storage calibration and model page sizes must agree')
    prev = {}; groups = [[], [], []]; observed = 0; missing = 0
    for req in (e for e in traces if e['event'] == 'request'):
        sid = req['sid']
        if req['turn'] > 0:
            observed += 1
            span = lengths.get(req['rid'])
            if span is None:
                missing += 1
            else:
                groups[bucket(prev[sid]//64)].append(span)
        prev[sid] = req['input_tokens']
    if observed != cfg['restores'] or missing or not all(groups):
        raise ValueError(f'Incomplete calibration coverage: {observed} recoveries, {missing} missing ownership spans, groups {list(map(len,groups))}')
    return {**baseline, 'page_us': storage['baseline_page_us'],
            'service_us_by_bucket': [round(statistics.median(g)) for g in groups],
            'use_model': 'target GPU request row bound after extend allocation to actual release, excluding retraction gaps',
            'calibration_run': cfg['run_id'], 'calibration_attempt': folder.name,
            'calibration_bucket_counts': list(map(len, groups)),
            'observed_host_tokens_at_pilot': pool['host_tokens'],
            'observed_device_tokens_at_pilot': pool['device_tokens'],
            'observed_page_bytes': pool['page_bytes']}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('runs',type=Path)
    cli.add_argument('--base',type=Path,default=Path('results/cpu_config.json'))
    cli.add_argument('--storage',type=Path,required=True,help='HiCacheFile calibration from target disk')
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    try:
        config=freeze(args.runs,json.loads(args.base.read_text()),json.loads(args.storage.read_text()))
    except (ValueError,FileNotFoundError) as err:
        cli.exit(2,str(err)+'\n')
    args.out.write_text(json.dumps(config,indent=2)+'\n')
