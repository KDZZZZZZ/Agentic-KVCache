"""Exhaust all suffixes of small trees, independently enumerating every K."""

import csv
from fractions import Fraction
from pathlib import Path
from random import Random

from endpoint_suffix import (
    PrefixEvaluator,
    child,
    lower,
    merged_bound,
    page,
    track_bound,
)
from check_policy import boundary_case, random_case, slow_child


def old_bound(state, indices):
    jobs = state.jobs
    mask = state._pending
    origin = state._optimistic_state()
    m, d = state.capacity, state.delta
    individual = sum(
        t for _, t, _, _ in page._candidates(jobs, mask, indices[1], m, d, origin)
    )
    rank = page._batch_bound(jobs, mask, m, d, origin, indices)
    due = sum(jobs[i][2] for i in indices[1] if mask[i])
    return state.cost + max(individual, rank) - due


def verify(jobs, cap, d):
    indices = page._indices(jobs, d)
    by_due = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    hot = sum(j[1] for j in jobs)
    counts = dict(
        leaves=0,
        prefixes=0,
        strict=0,
        endpoint_strict=0,
        exact_old=0,
        exact_merged=0,
        exact_new=0,
        gap_old=0,
        gap_merged=0,
        gap_new=0,
        crossing=0,
        second_wins=0,
    )

    def visit(state, prefix):
        if len(prefix) == len(jobs):
            counts["leaves"] += 1
            value = slow_child(jobs, cap, d, prefix)[0]
            assert lower(state, indices, by_due, hot) == value
            return value
        opt = min(
            visit(child(state, i), prefix + (i,))
            for i, active in enumerate(state._pending)
            if active
        )
        old = old_bound(state, indices)
        new = lower(state, indices, by_due, hot)
        merged = merged_bound(state, indices, by_due, hot)
        assert old <= merged <= new <= opt, (
            jobs,
            cap,
            d,
            prefix,
            old,
            merged,
            new,
            opt,
        )
        first = track_bound(state, min(hot, state.C), state._tracks[0], indices, by_due)
        counts["second_wins"] += new < first
        counts["gap_merged"] += opt - merged
        counts["endpoint_strict"] += new > merged
        counts["prefixes"] += 1
        counts["strict"] += new > old
        counts["crossing"] += state.L > state.C
        counts["exact_old"] += old == opt
        counts["exact_merged"] += merged == opt
        counts["exact_new"] += new == opt
        counts["gap_old"] += opt - old
        counts["gap_new"] += opt - new
        return opt

    visit(PrefixEvaluator(jobs, cap, d), ())
    return counts


def cases():
    rng = Random(270413)
    for trial in range(360):
        jobs, cap, d = (random_case if trial < 120 else boundary_case)(rng)
        jobs = jobs[: 6 if trial % 4 == 0 else 5]
        if trial % 5 == 0:
            jobs = [(n, r, Fraction(w, 3), Fraction(u, 2)) for n, r, w, u in jobs]
            d = Fraction(d, 5)
        yield dict(case=trial, n=len(jobs), **verify(jobs, cap, d))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    results = list(cases())
    folder = Path(__file__).parent / "results"
    folder.mkdir(exist_ok=True)
    with (folder / "endpoints.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print({k: sum(row[k] for row in results) for k in list(results[0])[2:]})
