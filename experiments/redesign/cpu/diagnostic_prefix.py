"""Post-hoc decision/regret audit on the previously frozen four-job instances."""
import csv
import gzip
import hashlib
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

from run import ARCHIVE, HERE, decide, write_csv, write_json
from scheduling_variants import ImmediateCost, PrefixEvaluator, page
from oracle import oracle


OUTPUT = HERE / 'results' / 'decision'
SOURCE = HERE / 'results' / 'synthetic' / 'runs.csv'
LABELS = ('seed', 'template', 'deadline', 'regime', 'memory')


def encode(x):
    return json.dumps(x, separators=(',', ':'))


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decisions(state, marginal, pending, indices):
    """Observe three ranked actions on a forced common planning prefix."""
    jobs, cap, delta = state.jobs, state.capacity, state.delta
    optimistic_state = state._optimistic_state()
    old_rows = {i: (time, lane, slots) for i, time, lane, slots in
                page._candidates(jobs, pending, indices[1], cap, delta, optimistic_state)}
    candidates = state.evaluate()
    assert candidates == marginal.evaluate()
    assert set(candidates) == set(old_rows)
    choices, nominations, scores = {}, {}, {}

    for method in ('E', 'Marginal', 'Ours'):
        def ready(i):
            time, lane, slots = old_rows[i]
            size, _, due, use = jobs[i]
            earliest = time if method == 'E' else candidates[i].earliest
            return earliest, earliest + use, max(lane, slots), due, size, i

        soon = min(candidates, key=ready)
        release = min(candidates, key=lambda i: (ready(i)[1], ready(i)))
        nominations[method] = (soon, release)
        primary = {}
        for i in dict.fromkeys((soon, release)):
            if method == 'E':
                # Mirror archive page.order_steps score at any *forced* prefix.
                optimistic = old_rows[i][0]
                after = page._next(jobs, optimistic_state, i, optimistic)
                mask = pending.copy()
                mask[i] = False
                individual = sum(t for _, t, _, _ in page._candidates(
                    jobs, mask, indices[1], cap, delta, after))
                rank = page._batch_bound(jobs, mask, cap, delta, after, indices)
                primary[i] = optimistic + max(individual, rank)
            elif method == 'Marginal':
                primary[i] = marginal._suffix_score(i, candidates[i])
            else:
                primary[i] = state._suffix_score(i, candidates[i])
        scores[method] = primary
        choices[method] = min(primary, key=lambda i: (primary[i], ready(i)))
    assert nominations['Marginal'] == nominations['Ours']
    assert choices['Ours'] == state.choose_next(candidates)
    assert choices['Marginal'] == marginal.choose_next(candidates)
    return choices, nominations, scores


def prefix_rows(cell_no, source):
    jobs = tuple(map(tuple, json.loads(source['jobs'])))
    m, delta = int(source['capacity']), int(source['delta'])
    ids = tuple(range(len(jobs)))
    perms = list(itertools.permutations(ids))
    totals = {p: page.fixed(jobs, m, p, delta).cost for p in perms}
    check_order = perms[cell_no % len(perms)]
    ordered_ref = oracle(jobs, m, order=check_order, delta=delta)
    assert ordered_ref == totals[check_order]
    # Independent unconstrained page-action optimum persisted in the frozen run.
    assert min(totals.values()) == int(source['OPT'])
    deadline_order = tuple(sorted(ids, key=lambda i: jobs[i][2]))
    root_zero = totals[deadline_order] == 0
    full_paths = {p: tuple(decide(p, jobs, m, delta).order) for p in ('E', 'Marginal', 'Ours')}
    raw_e = tuple(page.order_steps(jobs, m, delta))
    indices = page._indices(jobs, delta)
    meta = {k: source[k] for k in LABELS}
    meta['case_index'] = cell_no
    audit = dict(**meta, independent_order=encode(check_order), independent_cost=ordered_ref,
                 all_order_min=min(totals.values()), independent_free_opt=int(source['OPT']))
    rows = []
    for length in range(len(jobs)-1):
        for prefix in itertools.permutations(ids, length):
            state = PrefixEvaluator(jobs, m, delta)
            marginal = ImmediateCost(jobs, m, delta)
            mask = [True] * len(jobs)
            for i in prefix:
                state.commit(i)
                marginal.commit(i)
                mask[i] = False
            child_best = {}
            for i, active in enumerate(mask):
                if active:
                    child = prefix + (i,)
                    child_best[i] = min(v for p, v in totals.items() if p[:length+1] == child)
            if prefix:
                sub = [jobs[i] for i in prefix]
                assert state.cost == page.fixed(sub, m, range(length), delta).cost
            q = {i: v-state.cost for i, v in child_best.items()}
            value = min(q.values())
            assert value >= 0
            optimal = [i for i, v in q.items() if v == value]
            c, noms, scores = decisions(state, marginal, mask, indices)
            if raw_e[:length] == prefix:
                assert c['E'] == raw_e[length]
            row = dict(**meta, depth=length, remaining=len(q), prefix=encode(prefix),
                       root_zero=root_zero, prefix_F=state.cost, conditional_full_J=min(child_best.values()),
                       residual_value=value, residual_zero=value==0,
                       Q_by_job=encode(q), optimal_jobs=encode(optimal), optimum_count=len(optimal))
            for method in ('E', 'Marginal', 'Ours'):
                n = noms[method]
                nominated = set(n)
                on_path = full_paths[method][:length] == prefix
                if on_path:
                    assert (deadline_order[length] if root_zero else c[method]) == full_paths[method][length]
                row.update({method+'_ready': n[0], method+'_release': n[1],
                            method+'_candidates': len(nominated), method+'_score': encode(scores[method]),
                            method+'_score_tie': len(nominated)>1 and len(set(scores[method].values()))==1,
                            method+'_covers_opt': bool(nominated.intersection(optimal)),
                            method+'_missed_optimal_jobs': encode(sorted(set(optimal)-nominated)),
                            method+'_action': c[method], method+'_regret': q[c[method]]-value,
                            method+'_on_executed_plan': on_path})
            row['E_vs_exact_C_diff'] = set(noms['E']) != set(noms['Ours'])
            rows.append(row)
    return rows, audit


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for baseline in ('E', 'Marginal'):
            names = ['all', 'root_zero='+str(r['root_zero']), 'residual_zero='+str(r['residual_zero']),
                     'depth='+str(r['depth']), 'exact_C='+str(r['Ours_candidates']),
                     'seed='+r['seed'], 'regime='+r['regime'], 'deadline='+r['deadline'],
                     'memory='+r['memory'], 'candidate_sets_differ='+str(r['E_vs_exact_C_diff'])]
            if r['Ours_on_executed_plan'] and r[baseline+'_on_executed_plan']:
                names.append('both_executed_plan')
                if not r['root_zero']:
                    names.append('both_executed_ungated')
            if not r['root_zero'] and not r['residual_zero']:
                names.append('root_ungated_and_residual_positive')
            for name in names:
                groups[name,baseline].append(r)
    output = []
    for (s, base), group in groups.items():
        diff = [r for r in group if r['Ours_action'] != r[base+'_action']]
        deltas = [r['Ours_regret']-r[base+'_regret'] for r in diff]
        output.append(dict(stratum=s, comparison='Ours/'+base, denominator=len(group),
                    differing_actions=len(diff), disagreement_rate=len(diff)/len(group),
                    ours_covers_opt=sum(r['Ours_covers_opt'] for r in group),
                    control_covers_opt=sum(r[base+'_covers_opt'] for r in group),
                    ours_opt_action=sum(r['Ours_regret']==0 for r in group),
                    control_opt_action=sum(r[base+'_regret']==0 for r in group),
                    ours_primary_ties=sum(r['Ours_score_tie'] for r in group),
                    control_primary_ties=sum(r[base+'_score_tie'] for r in group),
                    candidate_sets_differ=sum(r['E_vs_exact_C_diff'] if base=='E' else 0 for r in group),
                    on_diff_ours_lower=sum(x<0 for x in deltas), on_diff_equal=deltas.count(0),
                    on_diff_ours_higher=sum(x>0 for x in deltas),
                    on_diff_ours_mean_regret=statistics.mean(r['Ours_regret'] for r in diff) if diff else '',
                    on_diff_control_mean_regret=statistics.mean(r[base+'_regret'] for r in diff) if diff else '',
                    on_diff_mean_abs_regret_difference=statistics.mean(map(abs,deltas)) if diff else '',
                    on_diff_mean_signed_ours_minus_control=statistics.mean(deltas) if diff else ''))
    return output


def main():
    OUTPUT.mkdir(exist_ok=True)
    rows, checks = [], []
    with SOURCE.open(encoding='utf-8', newline='') as f:
        source = [r for r in csv.DictReader(f) if r['policy']=='Ours']
    assert len(source) == 288 and len({tuple(r[k] for k in LABELS) for r in source}) == 288
    for i, instance in enumerate(source):
        new, audit = prefix_rows(i, instance)
        rows.extend(new)
        checks.append(audit)
    assert len(rows)==4896 and sum(r['remaining'] for r in rows)==11520
    file = OUTPUT/'prefixes.csv.gz'
    tmp = file.with_suffix('.gz.tmp')
    with gzip.open(tmp, 'wt', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)
    write_csv(OUTPUT/'oracle_checks.csv', checks)
    write_csv(OUTPUT/'prefix_summary.csv', summarize(rows))
    sources = (SOURCE, HERE/'diagnostic_protocol.md', Path(__file__), ARCHIVE/'page.py', ARCHIVE/'oracle.py',
               ARCHIVE/'policies.py', HERE/'scheduling_variants.py',
               HERE.parents[1]/'prefix-study'/'prefix_solver.py')
    write_json(OUTPUT/'prefix_manifest.json', dict(
        cases=288, full_orders=6912, independently_checked_fixed_orders=288,
        independent_free_optima=288, common_prefixes=4896, possible_actions=11520,
        analysis='post-hoc; ungated choices on arbitrary forced planning prefixes',
        command='python -B experiments/redesign/cpu/diagnostic_prefix.py',
        sha256={str(p.relative_to(HERE.parents[2])): checksum(p) for p in sources}))
    print('Verified 6,912 full orders, 4,896 common prefixes and 11,520 next-action values.', flush=True)


if __name__ == '__main__':
    main()
