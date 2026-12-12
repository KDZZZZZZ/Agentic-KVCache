"""Exhaustive page-event checks for the prefix evaluator. Run with python -B."""

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import inf, lcm
from pathlib import Path
from random import Random
from typing import NamedTuple


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "kv-replay" / "kv_experiments"
SEED = 319013


class Values(NamedTuple):
    cost: object
    earliest: object
    earliest_at_min_cost: object


INFEASIBLE = Values(inf, inf, inf)


def best(values):
    """The last-start and total-wait objectives may choose different paths."""
    cost, earliest, last_at_cost = INFEASIBLE
    for value in values:
        earliest = min(earliest, value.earliest)
        if (value.cost, value.earliest_at_min_cost) < (cost, last_at_cost):
            cost, last_at_cost = value.cost, value.earliest_at_min_cost
    return Values(cost, earliest, last_at_cost)


@dataclass(frozen=True)
class Case:
    jobs: tuple
    capacity: int
    delta: object

    def ordered(self, order):
        return Case(tuple(self.jobs[i] for i in order), self.capacity, self.delta)

    def ticks(self):
        scale = lcm(*(Fraction(t).denominator for _, _, w, u in self.jobs for t in (w, u)),
                    Fraction(self.delta).denominator)
        jobs = tuple((n, r, int(w*scale), int(u*scale)) for n, r, w, u in self.jobs)
        return jobs, int(self.delta*scale), scale


def page_oracle(case, *, charged=None, keep=None, kept_total=None, latest=None):
    """Try all trims, all interleaved reads, and idling until the next useful event.

    Jobs are in the required resumption order. If only the first 'charged' jobs
    count, all jobs must still finish. This independently tests whether discarding
    the rest of the instance preserves the cost and last start of the prefix.
    'latest' optionally constrains starts to test whether two optima can coexist.
    """
    jobs, delta, scale = case.ticks()
    count = len(jobs)
    charged = count if charged is None else charged
    if count == 0:
        return Values(0, 0, 0)
    assert 1 <= charged <= count
    size, resident, due, duration = zip(*jobs)
    deadlines = [inf if t is None else t*scale for t in latest] if latest else [inf]*count

    @lru_cache(maxsize=None)
    def search(now, hot, releases, reading=-1, done_at=0):
        # A dispatched read owns its slot until completion. No second read can
        # start in that interval, including when a tool returns or pages release.
        hot = list(hot)
        if reading >= 0 and done_at == now:
            hot[reading] += 1
            reading = -1
        releases = [(end, n) for end, n in releases if end > now]
        extra = target = 0
        for i in range(count):
            if hot[i] < 0:
                continue
            if hot[i] != size[i] or due[i] > now:
                break
            if now > deadlines[i]:
                return INFEASIBLE
            hot[i] = -1
            if i < charged:
                extra += now - due[i]
            if i == charged-1:
                target = now
            if duration[i]:
                releases.append((now+duration[i], size[i]))
        else:
            return Values(extra, target, target)

        # i is the earliest request still awaiting resumption. Starting a ready
        # use sooner never hurts either objective and can only release slots sooner.
        hot, releases = tuple(hot), tuple(sorted(releases))
        ready_event = due[i] if hot[i] == size[i] and due[i] > now else inf
        if reading >= 0:
            rest = search(min(done_at, ready_event), hot, releases, reading, done_at)
        else:
            choices = []
            idle_end = min(ready_event, releases[0][0] if releases else inf)
            if idle_end < inf:
                choices.append(search(idle_end, hot, releases))
            occupied = sum(p for p in hot if p >= 0) + sum(n for _, n in releases)
            if occupied < case.capacity:
                for j, pages in enumerate(hot):
                    if 0 <= pages < size[j]:
                        finish = now+delta
                        choices.append(search(min(finish, ready_event), hot, releases, j, finish))
            rest = best(choices)
        return Values(extra+rest.cost, max(target, rest.earliest),
                      max(target, rest.earliest_at_min_cost))

    choices = product(*(range(r+1) for r in resident)) if keep is None else [keep]
    answer = best(search(0, tuple(k), ()) for k in choices
                  if sum(k) <= case.capacity and (kept_total is None or sum(k) == kept_total))
    search.cache_clear()
    return Values(*(Fraction(v, scale) if v != inf else inf for v in answer))


def ten_slot():
    case = Case(((4, 0, 4, Fraction(15, 4)), (4, 0, 8, 1), (10, 10, 15, 1)), 10, 1)
    ab = page_oracle(case.ordered((0, 1)))
    abh = page_oracle(case)
    two = page_oracle(case, keep=(0, 0, 2))
    three = page_oracle(case, keep=(0, 0, 3))
    assert ab.cost == 0 and abh == (1, Fraction(63, 4), 16)
    assert two == (1, 16, 16) and three == (Fraction(3, 2), Fraction(63, 4), Fraction(63, 4))
    return case, {"F_AB": ab.cost, "F_ABH": abh.cost, "delta_H": abh.cost-ab.cost,
                  "earliest_H": abh.earliest, "earliest_H_at_min_prefix_cost": abh.earliest_at_min_cost,
                  "H_wait_at_earliest": abh.earliest-15,
                  "keep_H_2": two._asdict(), "keep_H_3": three._asdict()}


def nonnested():
    case = Case(((1, 0, 5, 1), (1, 0, 10, 1), (1, 1, 11, 1)), 2, 5)
    before = page_oracle(case.ordered((0, 1)))
    after = page_oracle(case)
    preserve = page_oracle(case, latest=(5, 10, None))
    assert (before.cost, after.cost, preserve.cost) == (0, 1, 4)
    return case, {"input": vars(case), "F_AB": before.cost, "F_ABH": after.cost,
                  "best_ABH_cost_if_AB_keeps_zero_wait": preserve.cost}


def all_cases():
    # All multisets on this finite grid, then *every* labeled resumption order.
    profiles = [(1, 0, 0, 0), (1, 1, 1, 0), (2, 0, 1, 1),
                (2, 1, 2, 1), (2, 2, 0, 2)]
    for n_jobs in range(1, 4):
        for jobs in combinations_with_replacement(profiles, n_jobs):
            for capacity in range(max(max(n for n, *_ in jobs), sum(x[1] for x in jobs)), 4):
                for delta in (1, 2):
                    yield "finite_grid", Case(jobs, capacity, delta)
    rng = Random(SEED)
    for k in range(48):
        n_jobs = 3+k%2
        sizes = [rng.choice((1, 1, 2)) for _ in range(n_jobs)]
        capacity = rng.randint(max(sizes), min(5, sum(sizes)))
        rem = capacity
        jobs = []
        for size in sizes:
            hot = rng.randint(0, min(size, rem))
            rem -= hot
            jobs.append((size, hot, Fraction(rng.randrange(20), 3), Fraction(rng.randrange(12), 4)))
        yield "seeded_rational", Case(tuple(jobs), capacity, Fraction(rng.randint(1, 8), 3))
    # Two siblings cross the same endpoint. When either is appended, crossing
    # persists into the other child. The two endpoint totals need not tie.
    for use in (1, Fraction(5, 2), 4):
        yield "crossing_family", Case(((1, 0, 5, use), (1, 0, 10, 1),
                                       (1, 1, 10+use, 1), (1, 1, 10+use, 2)), 2, 5)
    yield "deadlocked_virtual_track", Case(((2, 0, 0, 0), (1, 1, 0, 0)), 2, 2)


def json_exact(x):
    if isinstance(x, Fraction):
        return x.numerator if x.denominator == 1 else str(x)
    raise TypeError(type(x).__name__)


class Mismatch(Exception):
    def __init__(self, case, order, what, actual, expected):
        super().__init__(what)
        self.record = {"input": vars(case), "order": order, "what": what,
                       "actual": actual, "expected": expected}


def track_oracle(prefix, kept):
    """Hold virtual surplus in unavailable slots, or try every physical trim at K."""
    if kept > prefix.capacity:
        return INFEASIBLE
    hot = tuple(job[1] for job in prefix.jobs)
    if kept > sum(hot):
        effective = prefix.capacity-(kept-sum(hot))
        if any(job[0] > effective for job in prefix.jobs):
            return INFEASIBLE
        return page_oracle(Case(prefix.jobs, effective, prefix.delta), keep=hot)
    return page_oracle(prefix, kept_total=kept)


def smallest_f_t_failure(case, order):
    """Discard irrelevant jobs while the same F/T discrepancy still reproduces."""
    from prefix_solver import PrefixEvaluator

    for keep_count in range(1, len(case.jobs)+1):
        for kept in combinations(range(len(case.jobs)), keep_count):
            if order[-1] not in kept:
                continue
            subset = case.ordered(kept)
            selected = tuple(kept.index(i) for i in order if i in kept)
            state = PrefixEvaluator(subset.jobs, subset.capacity, subset.delta)
            for i in selected[:-1]:
                state.commit(i)
            observed = state.evaluate()[selected[-1]]
            reference = page_oracle(subset.ordered(selected))
            if (observed.cost, observed.earliest) != (reference.cost, reference.earliest):
                return {"input": vars(subset), "order": selected,
                        "actual": (observed.cost, observed.earliest),
                        "expected": (reference.cost, reference.earliest)}


def verify_case(case, totals, check_continuations=False):
    from oracle import oracle as free_page_oracle
    from prefix_solver import PrefixEvaluator

    ids = tuple(range(len(case.jobs)))
    roots = {}
    full_costs = []
    scaled, delta_ticks, scale = case.ticks()

    def check(condition, order, label, actual, expected):
        if not condition:
            error = Mismatch(case, order, label, actual, expected)
            if label == "F and T against page events":
                error.record["smallest_subinstance"] = smallest_f_t_failure(case, order)
            raise error

    for length in range(len(ids)+1):
        for prefix in permutations(ids, length):
            state = PrefixEvaluator(case.jobs, case.capacity, case.delta)
            telescoped = 0
            for i in prefix:
                value = state.evaluate()[i]
                telescoped += value.cost-state.cost
                state.commit(i)
            expected_parent = roots.get(prefix, Values(0, 0, 0))
            check(telescoped == state.cost == expected_parent.cost, prefix,
                  "telescoping and committed cost", [telescoped, state.cost], expected_parent.cost)
            # White-box check of both maintained states, including hypothetical
            # surplus reservation. Public F/T are independently checked below.
            truncated = case.ordered(prefix)
            for offset, track in enumerate(state._tracks):
                kept = state.ceiling + offset
                reference = track_oracle(truncated, kept)
                actual = (track.cost, track.last) if track is not None else (inf, inf)
                check(actual == (reference.cost, reference.earliest), prefix,
                      f"track at K={kept}", actual, (reference.cost, reference.earliest))
                totals["fixed_total_track_checks"] += 1
                if track is None and kept <= case.capacity:
                    totals["deadlocked_tracks_within_capacity"] += 1
            candidates = state.evaluate()
            remaining = sorted(set(ids)-set(prefix))
            check(sorted(candidates) == remaining, prefix, "set of remaining children",
                  sorted(candidates), remaining)
            if not remaining:
                full_costs.append(state.cost)
                totals["complete_order_telescopes"] += 1
                continue
            totals["parents"] += 1
            if state.ceiling > sum(case.jobs[i][1] for i in prefix):
                totals["parents_with_ceiling_above_hot_total"] += 1
            if state.ceiling == case.capacity:
                totals["parents_with_upper_track_above_capacity"] += 1
            if prefix and state.lower > state.ceiling:
                totals["already_crossed_parents"] += 1
            crossed = 0
            for i in remaining:
                child = prefix+(i,)
                candidate = candidates[i]
                reference = page_oracle(case.ordered(child))
                roots[child] = reference
                check((candidate.cost,candidate.earliest) == (reference.cost,reference.earliest),
                      child, "F and T against page events", [candidate.cost,candidate.earliest],
                      [reference.cost,reference.earliest])
                check(candidate.optimistic <= candidate.earliest < candidate.optimistic+case.delta,
                      child, "strict additive bound", [candidate.optimistic, candidate.earliest], case.delta)
                check(candidate.cost >= state.cost, child, "nonnegative marginal cost",
                      candidate.cost-state.cost, ">= 0")
                if all(w % case.delta == 0 and u % case.delta == 0 for _, _, w, u in case.jobs):
                    check(candidate.earliest == candidate.optimistic, child, "aligned equality",
                          candidate.earliest, candidate.optimistic)
                    totals["aligned_extensions"] += 1
                if reference.earliest != reference.earliest_at_min_cost:
                    totals["extensions_with_separate_minimizers"] += 1
                if candidate.earliest > candidate.optimistic:
                    totals["extensions_with_strict_optimistic_gap"] += 1
                child_state = PrefixEvaluator(case.jobs, case.capacity, case.delta)
                for j in child:
                    child_state.commit(j)
                check(child_state.lower <= child_state.ceiling+1, child, "endpoint adjacency",
                      [child_state.lower, child_state.ceiling], "L <= C+1")
                if child_state.ceiling < state.ceiling:
                    totals["ceiling_drops"] += 1
                if child_state.lower > child_state.ceiling:
                    crossed += 1
                    check((child_state.lower, child_state.ceiling) == (state.ceiling+1, state.ceiling),
                          child, "shared crossing endpoints", [child_state.lower,child_state.ceiling],
                          [state.ceiling+1,state.ceiling])
                if state.lower > state.ceiling:
                    check((state.lower,state.ceiling) == (child_state.lower,child_state.ceiling),
                          child, "crossed endpoints remain fixed", [child_state.lower,child_state.ceiling],
                          [state.lower,state.ceiling])
                if check_continuations and len(child)<len(ids):
                    others = sorted(set(ids)-set(child))
                    full = best(page_oracle(case.ordered(child+tail), charged=len(child))
                                for tail in permutations(others))
                    check((full.cost,full.earliest) == (reference.cost,reference.earliest),
                          child, "full feasible continuation", full, reference)
                    totals["full_instance_prefix_checks"] += 1
                totals["extensions"] += 1
            totals["crossing_children"] += crossed
            if crossed > 1:
                totals["parents_with_multiple_crossing_children"] += 1
    global_minimum = Fraction(free_page_oracle(scaled, case.capacity, delta=delta_ticks), scale)
    check(min(full_costs) == global_minimum, (), "free-order oracle", min(full_costs), global_minimum)
    totals["global_free_optimum_checks"] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"oracle_results.json")
    parser.add_argument("--examples-only", action="store_true",
                        help="run the independent reference for both constructed examples")
    args = parser.parse_args()
    sys.path.insert(0, str(ARCHIVE))
    big, example = ten_slot()
    other, true_nonnested = nonnested()
    virtual_case = Case(((2, 0, 0, 0),), 1, 2)
    # An extra hypothetical retained page occupies a slot in a two-slot pool.
    assert page_oracle(virtual_case, keep=(0,)).cost == inf
    results = {"status": "passed", "method": "page/interleaving search over all initial trims",
               "seed": SEED, "ten_slot": example, "nonnested": true_nonnested,
               "one_surplus_slot_deadlocks_the_two_page_cold_prefix": True}
    if args.examples_only:
        print(json.dumps(results, indent=2, default=json_exact))
        return
    from prefix_solver import PrefixEvaluator
    totals = Counter()
    groups = Counter()
    try:
        for group, case in all_cases():
            do_full = group == "crossing_family" or group == "seeded_rational" and groups[group]<6
            verify_case(case, totals, do_full)
            groups[group] += 1
        verify_case(other, totals, True)
        groups["nonnested_example"] += 1
        state = PrefixEvaluator(big.jobs, big.capacity, big.delta)
        for i in (0, 1):
            state.commit(i)
        h = state.evaluate()[2]
        if state.cost != 0 or h.cost != 1 or h.earliest != Fraction(63,4):
            raise Mismatch(big, (0,1,2), "ten-slot example",
                           [state.cost,h.cost,h.earliest], [0,1,Fraction(63,4)])
    except Mismatch as exc:
        results.update(status="failed", counterexample=exc.record)
    results.update(all_prefix_case_counts=groups, full_tree_counts=totals)
    def serial(value):
        if isinstance(value, dict):
            return {key: serial(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [serial(item) for item in value]
        return "infinity" if value == inf else value

    output = json.dumps(serial(results), indent=2, default=json_exact, allow_nan=False)
    args.output.write_text(output+"\n", encoding="utf-8")
    print(output)
    if results["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
