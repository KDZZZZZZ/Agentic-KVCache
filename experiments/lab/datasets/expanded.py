"""Build larger six-transition packs with the original frozen calibration."""
import argparse
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'redesign' / 'data'
sys.path.insert(0, str(DATA))
import freeze  # noqa: E402


def select(choices, cal_ids, users):
    if users is None:
        return choices.keys() - cal_ids, {}
    held_out = {users[s] for s in cal_ids}
    test = {s for s in choices if users[s] not in held_out}
    return test, dict(
        developer_counts=dict(cal=len(held_out), test1=len({users[s] for s in test})),
        calibration_developer_sessions_excluded=len(choices) - len(test),
    )


def build(name, raw, out):
    path = DATA / f'{name}.json.gz'
    sha = freeze.digest(path)
    if sha != json.loads((DATA / f'{name}.manifest.json').read_text())['file_sha256']:
        raise ValueError(f'{name} frozen pack checksum mismatch')
    with gzip.open(path, 'rt', encoding='utf-8') as src:
        base = json.load(src)
    choices, _, meta, users = (freeze.tracelab(raw, base['baseline_page_us'])
                               if name == 'tracelab' else freeze.freeinference(raw))
    if meta['depth'] != 6 or meta['hashes'] != base['hashes']:
        raise ValueError('unexpected chain depth or source revision')
    estimates = base['u_hat_by_bucket']

    def session(sid):
        records = []
        for row in choices[sid]:
            n = row['n_pages']
            bucket = '0' if n <= 96 else '1' if n <= 192 else '2'
            records.append(dict(row, u_hat_us=estimates[bucket]))
        return dict(session_id=sid, records=records)

    original = base['sets']
    for pack in original.values():
        for item in pack:
            if session(item['session_id']) != item:
                raise ValueError('extracted record differs from original frozen pack')
    cal_ids = {s['session_id'] for s in original['cal']}
    test, extra = select(choices, cal_ids, users)
    previous = {s['session_id'] for k, pack in original.items() if k != 'cal' for s in pack}
    if not previous <= test or test & cal_ids:
        raise ValueError('unexpected split overlap or loss of original test sessions')
    salt = name + '/xl'
    sets = dict(cal=original['cal'], test1=[session(s) for s in freeze.ordered(test, salt)])
    meta.update(extra, dataset=meta['dataset'] + 'XL', basis='expanded',
                parent_sha256=sha, original_test_sessions_reused=len(previous),
                split_seed=freeze.SEED, test_order_salt=salt, eligible=len(choices),
                split_counts={k: len(v) for k, v in sets.items()},
                unused_eligible=len(choices) - len(cal_ids) - len(test),
                calibration=base['calibration'], u_hat_by_bucket=estimates,
                old_session_overlap=base['old_session_overlap'], sessions_shared_between_splits=0)
    target = out / f'{name}_xl.json.gz'
    freeze.gzjson(target, dict(**meta, sets=sets))
    meta['file_sha256'] = freeze.digest(target)
    (out / f'{name}_xl.manifest.json').write_text(json.dumps(meta, indent=2) + '\n',
                                                 encoding='utf-8', newline='\n')
    print(target, meta['split_counts'], meta['file_sha256'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=HERE)
    args = parser.parse_args()
    for dataset in ('tracelab', 'freeinference'):
        build(dataset, args.raw, args.out)
