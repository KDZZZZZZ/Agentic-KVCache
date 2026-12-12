"""Verify coverage and reduce paired measurements without pooling individual turns."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import pandas as pd

from e2 import load, calibrate, shape, one_snapshot
from page import order_steps, solve
from paper_experiments import MAIN,SSD
from simulator import simulate


def paired(frame):
    return {other:dict(lower=int((frame.E<frame[other]).sum()),equal=int((frame.E==frame[other]).sum()),
                       higher=int((frame.E>frame[other]).sum())) for other in frame if other!='E'}


def replay_full_policy(rows):
    """Compare archived E results with the normal runner and count actual planning branches."""
    packs = load()
    _, use = calibrate(packs['cal'])
    totals = {}
    for stage, runs in rows.groupby('stage'):
        zero_returns = searches = 0
        for row in runs.itertuples(index=False):
            turns = shape(packs[row.pack][:row.concurrency], use)
            hot = None
            if stage == 'snapshot':
                turns, _, hot = one_snapshot(turns, row.turn, row.capacity)
            with (patch('policies.solve', wraps=solve) as full_policy,
                  patch('page.order_steps', wraps=order_steps) as search):
                observed = simulate(turns, row.capacity, row.page_us, 'E', batch=row.batch,
                                    mode='soft', initial=hot)
            assert (observed['J_us'], observed['read_pages'], observed['replans']) == (
                row.J_us, row.read_pages, row.replans
            ), (row.pack, row.concurrency, row.tier, row.bw, row.turn)
            assert full_policy.call_count == row.replans
            assert search.call_count <= full_policy.call_count
            searches += search.call_count
            zero_returns += full_policy.call_count - search.call_count
        totals[stage] = dict(runs=len(runs), zero_return=zero_returns, positive_search=searches)
    return totals


def audit():
    results=Path('results')
    total=pd.concat([pd.read_csv(results/f'paper_test{i}.csv') for i in (1,2,3)])
    assert len(total)==9828 and total.peak_pages.le(total.capacity).all()
    assert set(total.policy)==set(MAIN)
    assert total.recoveries.eq(total.concurrency*total.stage.map(dict(closed=6,snapshot=1))).all()
    assert not total.duplicated(['pack','concurrency','tier','bw','stage','turn','policy']).any()
    calc=total.query("stage=='closed'").pivot(index=['pack','concurrency','tier','bw'],columns='policy',values='J_us')
    assert calc.shape==(108,13) and not calc.isna().any().any()
    tiny=pd.read_csv(results/'paper_tiny.csv')
    assert len(tiny)==13000 and tiny.within_static_opt.all()
    costs=pd.read_csv(results/'e1.csv')
    raw=pd.read_json(results/'paper_disk.jsonl',lines=True)
    assert raw.status.eq('complete').all() and not raw.duplicated(['pack','tier','policy','rep']).any()
    assert raw.peak_pages.le(raw.capacity).all() and raw.recoveries.eq(8).all()
    assert (raw.read_pages*raw.page_bytes==raw.logical_read_bytes).all()
    assert (raw.groupby('pack').size()==pd.Series({'cal':20,'test1':60,'test2':60,'test3':60})).all()
    disk=pd.read_csv(results/'paper_disk_matched.csv')
    assert len(disk)==len(raw) and set(disk.policy)==set(SSD)
    by_key=['pack','tier','policy','rep']
    assert disk.set_index(by_key).J_us.sort_index().equals(raw.set_index(by_key).J_us.sort_index())
    test=disk[disk.pack!='cal']
    group=test.groupby(['pack','tier','policy'])
    assert (group.size()==3).all()
    wid=group.J_us.median().unstack('policy')
    io=group.read_pages.median().unstack('policy')
    sim=group.matched_sim_J_us.first().unstack('policy')
    secondary=pd.read_csv(results/'freeinference_paper.csv')
    sec=secondary.pivot(index=['pack','pressure','block_us'],columns='policy',values='J_us')
    assert sec.shape==(27,13) and not sec.isna().any().any()
    sel=json.loads((results/'paper_gpu_selection.json').read_text())
    assert sel['selected']=='CacheWise'
    gpu=pd.read_csv('gpu/paper_matrix.csv')
    assert len(gpu)==70 and gpu.run_id.is_unique and set(gpu.query("phase=='pilot'").pack)=={'cal'}
    attempts=pd.read_csv(results/'gpu_status/runs.csv')
    completed=attempts.query("phase=='formal' and status=='finished' and expected==observed")
    schema=json.loads(Path('frozen/manifest.json').read_text())
    for f,checksum in schema['file_hashes'].items():
        assert hashlib.sha256((Path('frozen')/f).read_bytes()).hexdigest()==checksum
    older=json.loads(Path('comparison.json').read_text())
    rerun=json.loads((results/'archive_rerun.json').read_text())
    assert older['groups']==rerun['groups']
    return dict(
        exact=dict(cases=len(costs),hits=int(costs.extra_ms.eq(0).sum()),zero=int(costs.optimal_ms.eq(0).sum()),
                   mean_extra_ms=costs.extra_ms.mean(),max_extra_ms=int(costs.extra_ms.max())),
        main_rows=len(total),closed_settings=len(calc),main_comparisons=paired(calc),
        full_policy_planning_branches=replay_full_policy(total[total.policy=='E']),
        real_io=dict(rows=len(raw),test_repetitions=len(test),test_conditions=len(group),
                     per_pack_median_comparisons=paired(wid),per_rep_comparisons=paired(
                         test.pivot(index=['pack','tier','rep'],columns='policy',values='J_us')),
                     simulation_below_observed_median=int((wid>sim).to_numpy().sum()),
                     simulation_above_observed_median=int((wid<sim).to_numpy().sum()),
                     total_logical_test_bytes=int(test.logical_read_bytes.sum()),
                     total_kernel_test_bytes=int(test.process_read_bytes.sum()),
                     test_runs_with_kernel_reads=int(test.process_read_bytes.gt(0).sum()),
                     test_runs_with_logical_reads=int(test.read_pages.gt(0).sum()),
                     sum_median_read_pages={n:int(io[n].sum()) for n in io}),
        secondary_rows=len(secondary),secondary_comparisons=paired(sec),
        formal_gpu_rows=int(gpu.phase.eq('formal').sum()),formal_gpu_completed=int(completed.run_id.nunique()))


if __name__=='__main__':
    result=audit()
    Path('results/run_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Verified tiny, CPU primary, secondary, storage repetitions, frozen data and GPU manifest.')
