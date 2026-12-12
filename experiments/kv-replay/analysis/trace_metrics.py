"""Rebuild comparable multi-metric summaries from the frozen trace experiments."""
import csv
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'kv_experiments'
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from e2 import calibrate, load, shape
from paper_experiments import MAIN
from simulator import simulate

RESULTS = ROOT / 'results'
OUT = Path(__file__).resolve().parent / 'tables'
OUT.mkdir(exist_ok=True)
PACKS = ('test1', 'test2', 'test3')
CAPS, estimates = calibrate(load()['cal'])
config = json.loads((RESULTS / 'cpu_config.json').read_text())
assert CAPS == config['capacity'] and estimates == config['service_us_by_bucket']
packs = load()


def nearest(values, percent):
    return sorted(values)[math.ceil(len(values) * percent / 100) - 1]


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False)


def add_waits(result):
    resumes = [e for e in result['events'] if e['event'] == 'resume']
    waits = [e['at'] - e['due'] for e in resumes]
    assert len(waits) == result['recoveries'] and min(waits) >= 0
    assert sum(waits) == result['J_us'] and max(waits) == result['max_us']
    assert waits.count(0) == result['zeros'] and nearest(waits, 95) == result['p95_us']
    return resumes


cpu = pd.concat([read_csv(RESULTS / f'paper_{p}.csv') for p in PACKS], ignore_index=True)
assert len(cpu) == 9828 and not cpu.duplicated(['pack','stage','tier','policy','concurrency','bw','turn']).any()
closed = cpu[cpu.stage == 'closed'].copy()
assert len(closed) == 1404 and len(closed.groupby(['pack','tier','bw','concurrency'])) == 108
selected = closed[(closed.concurrency == 12) & (closed.bw == 1)]
cpu_waits = []
traces = {pk: shape(packs[pk][:12], estimates) for pk in PACKS}
for row in selected.itertuples(index=False):
    obs = simulate(traces[row.pack], row.capacity, row.page_us, row.policy, batch=row.batch, mode='soft', actions=True)
    for k in obs:
        if k not in {'events', 'plan_cpu_ms'}:
            assert math.isclose(obs[k], getattr(row,k), rel_tol=0, abs_tol=1e-9), (row.pack, row.tier, row.policy, k)
    for e in add_waits(obs):
        cpu_waits.append(dict(pack=row.pack, tier=row.tier, policy=row.policy, session_rank=e['i'],
                              resume_no=e['turn']+1, due_us=e['due'], resume_us=e['at'], wait_ms=(e['at']-e['due'])/1000))
wait_frame = pd.DataFrame(cpu_waits)
assert len(wait_frame) == 8424 and not wait_frame.duplicated(['pack','tier','policy','session_rank','resume_no']).any()
cpu_detail = []
for (tier, policy), group in selected.groupby(['tier','policy']):
    waits = wait_frame[(wait_frame.tier == tier) & (wait_frame.policy == policy)].wait_ms.tolist()
    assert len(waits) == 216 and math.isclose(sum(waits), group.J_us.sum()/1000, abs_tol=1e-9)
    cpu_detail.append(dict(tier=tier, capacity_pages=CAPS[tier], policy=policy,
        runs=len(group), sessions=36, recoveries=len(waits), total_wait_ms=group.J_us.sum()/1000,
        mean_ms=statistics.mean(waits), p50_ms=nearest(waits,50), p95_ms=nearest(waits,95),
        p99_ms=nearest(waits,99), max_ms=max(waits), zero_count=waits.count(0), zero_pct=100*waits.count(0)/len(waits),
        over_100ms=sum(w>100 for w in waits), read_pages=group.read_pages.sum(),
        evicted_pages=group.evicted_pages.sum(), peak_pages=group.peak_pages.max(),
        capacity_refusals=group.capacity_refusals.sum(), replans=group.replans.sum(),
        plan_ms=group.plan_cpu_ms.sum(), plan_us_per_call=group.plan_cpu_ms.sum()*1000/group.replans.sum(),
        avg_session_completion_s=group.sum_jct_us.sum()/1e6/36,
        mean_pack_makespan_s=group.makespan_us.mean()/1e6))
cpu_detail = pd.DataFrame(cpu_detail)

disk_runs = read_csv(RESULTS / 'paper_disk_matched.csv')
raw_disk = [json.loads(line) for line in (RESULTS/'paper_disk.jsonl').open()]
assert len(raw_disk) == len(disk_runs) == 200
keys = ['pack','tier','policy','rep']
disk_check = disk_runs.set_index(keys,verify_integrity=True)
disk_waits = []
for row in raw_disk:
    key = tuple(row[k] for k in keys)
    for k in ('J_us','read_pages','peak_pages','logical_read_bytes','process_read_bytes'):
        assert disk_check.loc[key][k] == row[k]
    assert row['logical_read_bytes'] == row['read_pages']*row['page_bytes']
    for e in add_waits(row):
        disk_waits.append(dict(**{k:row[k] for k in keys}, session_rank=e['i'], resume_no=row['turn']+1,
                               due_us=e['due'], resume_us=e['at'], wait_ms=(e['at']-e['due'])/1000))
disk_waits = pd.DataFrame(disk_waits)
assert len(disk_waits)==1600 and not disk_waits.duplicated(keys+['session_rank']).any()
test_disk = disk_runs[disk_runs.pack!='cal']
disk_detail = []
for (pk,tier,policy), group in test_disk.groupby(['pack','tier','policy']):
    assert len(group) == 3 and set(group.rep) == {0,1,2}
    assert group.matched_sim_J_us.nunique() == 1
    disk_detail.append(dict(pack=pk,tier=tier,policy=policy,capacity_pages=group.capacity.iloc[0],
        reps=len(group),recoveries_per_rep=8,median_total_wait_ms=group.J_us.median()/1000,
        min_total_wait_ms=group.J_us.min()/1000,max_total_wait_ms=group.J_us.max()/1000,
        median_mean_wait_ms=group.mean_us.median()/1000,median_p95_wait_ms=group.p95_us.median()/1000,
        median_max_wait_ms=group.max_us.median()/1000,median_zero_count=group.zeros.median(),
        median_read_pages=group.read_pages.median(),median_evicted_pages=group.evicted_pages.median(),
        median_peak_pages=group.peak_pages.median(),median_kernel_read_MiB=group.process_read_bytes.median()/2**20,
        median_read_service_ms=group.read_service_us.median()/1000,matched_sim_total_wait_ms=group.matched_sim_J_us.iloc[0]/1000,
        matched_sim_read_pages=group.matched_sim_read_pages.iloc[0]))
disk_detail = pd.DataFrame(disk_detail)
published = read_csv(RESULTS/'paper_disk_summary.csv').set_index(keys[:3],verify_integrity=True).sort_index()
indexed = disk_detail.set_index(keys[:3]).sort_index()
for key,old_key in [('median_total_wait_ms','median_J_ms'),('median_read_pages','median_read_pages')]:
    pd.testing.assert_series_equal(indexed[key],published[old_key],check_dtype=False,check_names=False)


def head_to_head(frame, keys):
    pivot = frame.pivot(index=keys, columns='policy', values='J_us')
    assert not pivot.isna().any().any()
    rows = []
    for base in [p for p in MAIN if p != 'E']:
        delta = (pivot.E - pivot[base]) / 1000
        rows.append(dict(baseline=base, settings=len(delta), E_lower=(delta<0).sum(), equal=(delta==0).sum(),
                         E_higher=(delta>0).sum(), median_diff_ms=delta.median(),min_diff_ms=delta.min(),max_diff_ms=delta.max()))
    return pd.DataFrame(rows)


cpu_pairs = head_to_head(closed, ['pack','concurrency','tier','bw'])
other = read_csv(RESULTS/'freeinference_paper.csv')
second_pairs = head_to_head(other, ['pack','pressure','block_us'])
assert len(other)==351

# Recreate the middle block time and capacity to compute pooled quantiles.
from simulator import Turn
second_frozen = read_csv(RESULTS/'freeinference_sessions.csv')
second_est = json.loads((RESULTS/'freeinference_source.json').read_text())['estimate_us']
second_seq = {}
for pk, df in second_frozen[second_frozen.pack != 0].groupby('pack'):
    second_seq[pk] = [[Turn(r.prior_blocks, r.gap_us, second_est, r.use_proxy_us)
                       for r in group.sort_values('turn').itertuples()]
                      for _,group in df.groupby('sid',sort=False)]
middle = other[(other.pressure == .9) & (other.block_us == 500)]
second_waits = []
for row in middle.itertuples(index=False):
    obs = simulate(second_seq[row.pack],row.capacity_blocks,row.block_us,row.policy,batch=row.batch,
                   mode='soft',actions=True)
    for k in obs:
        if k not in {'events', 'plan_cpu_ms'}:
            assert math.isclose(obs[k], getattr(row,k),rel_tol=0,abs_tol=1e-8), (row.pack,row.policy,k)
    for ev in add_waits(obs):
        second_waits.append(dict(pack=row.pack,policy=row.policy,session_rank=ev['i'],resume_no=ev['turn']+1,
                                 due_us=ev['due'],resume_us=ev['at'],wait_ms=(ev['at']-ev['due'])/1000))
second_waits = pd.DataFrame(second_waits)
assert len(second_waits) == 2808 and not second_waits.duplicated(['pack','policy','session_rank','resume_no']).any()
second_detail = []
for policy, group in middle.groupby('policy'):
    waits = second_waits[second_waits.policy==policy].wait_ms.tolist()
    assert len(waits)==216 and math.isclose(sum(waits),group.J_us.sum()/1000,abs_tol=1e-7)
    second_detail.append(dict(policy=policy, capacity_blocks=int(group.capacity_blocks.iloc[0]), block_us=500,
                              recoveries=len(waits), total_wait_ms=group.J_us.sum()/1000, mean_ms=statistics.mean(waits),
                              p95_ms=nearest(waits,95),p99_ms=nearest(waits,99),max_ms=max(waits),
                              zero_count=waits.count(0),zero_pct=100*waits.count(0)/len(waits),
                              read_blocks=group.read_pages.sum(),evicted_blocks=group.evicted_pages.sum(),
                              peak_blocks=group.peak_pages.max()))
second_detail = pd.DataFrame(second_detail)
audit = json.loads((RESULTS/'run_audit.json').read_text())
assert all([r.E_lower,r.equal,r.E_higher] == [audit['main_comparisons'][r.baseline][k] for k in ('lower','equal','higher')]
           for r in cpu_pairs.itertuples())
heldout_trace = read_csv(ROOT/'frozen'/'turns.csv').sort_values(['pack','rank','turn'])
heldout_trace['prev_tokens'] = heldout_trace.groupby(['pack','rank']).input_tokens.shift(1)
heldout_trace = heldout_trace[(heldout_trace.pack != 'cal') & (heldout_trace.turn>0)].copy()
heldout_trace['pages'] = heldout_trace.prev_tokens.astype(int)//64
assert (heldout_trace.pages == heldout_trace.prior_input_lcp//64).all() and len(heldout_trace)==360

for title, content in [('cpu_aggregate',cpu_detail),('cpu_waits',wait_frame),('cpu_all',closed),('cpu_pairs',cpu_pairs),
                       ('disk_aggregate',disk_detail),('disk_all',disk_runs),('disk_waits',disk_waits),
                       ('second_all',other),('second_pairs',second_pairs),('second_detail',second_detail),
                       ('second_waits',second_waits),('heldout_trace',heldout_trace)]:
    content.to_csv(OUT/f'{title}.csv', index=False)
print('Checked 117 LMCache runs / 8,424 resumes, 39 FreeInference runs / 2,808 resumes, 200 real I/O runs / 1,600 resumes.')
