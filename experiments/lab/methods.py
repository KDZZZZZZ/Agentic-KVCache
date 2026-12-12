"""Built-in CPU lab planners, using the comparison suite's execution semantics."""

import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ARCHIVE = EXP / "kv-replay" / "kv_experiments"
CPU = EXP / "redesign" / "cpu"
TD = EXP / "time-domain"
COMPARISON = EXP.parent / "figures" / "comparison"
# These historical scripts import their siblings as top-level modules.
# Keep redesign/cpu/run.py ahead of the unrelated archive/run.py.
for folder in (COMPARISON, TD, ARCHIVE, CPU):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import catalog  # noqa: E402
import page  # noqa: E402
import policies  # noqa: E402
import scheduling_variants  # noqa: E402
import time_solver  # noqa: E402
from refinement import search  # noqa: E402

NAMES = (*catalog.ALL, "MDD-Guard")
_NATIVE = (*catalog.BASES, "MDD-Exact", "E", "Marginal", "Ours")


def policy(name):
    """The simulator uses this string to select eviction and replan behavior."""
    if name not in NAMES:
        raise ValueError(f"Unknown lab method {name!r}")
    return name if name in _NATIVE else "Ours"


def sources(name):
    """Files affecting this decision, in addition to the shared replay engine."""
    policy(name)  # reject typos even when computing a cache key
    paths = [Path(__file__).resolve(), COMPARISON / "catalog.py", ARCHIVE / "policies.py"]
    if name in catalog.BASES:
        if name not in ("A", "MDD-Base"):
            paths.append(ARCHIVE / "paper_policies.py")
        return tuple(paths)
    paths.append(ARCHIVE / "page.py")
    if name in catalog.CONTROL:
        return tuple(paths)
    paths.append(EXP / "prefix-study" / "prefix_solver.py")
    if name in ("Ours", "Marginal", "MDD-Guard"):
        paths.append(CPU / "scheduling_variants.py")
    else:
        paths.append(TD / "time_solver.py")
        if name in catalog.REFINE or name in ("Ours + Head", "Head-W3 / Linear"):
            paths.append(TD / "refinement" / "search.py")
    return tuple(paths)


def _guard(jobs, capacity, delta):
    """Ours already guards against EDD. Keep it on ties with exact MDD.

    This bounds static ordered wait only. Soft replay can change the order
    and residency after each decision, so replay wait need not improve.
    """
    incumbent = scheduling_variants.solve_with_prefixes(jobs, capacity, delta)
    if incumbent.cost:
        order = policies.decide("MDD-Base", jobs, capacity, delta).order
        if order != incumbent.order:
            candidate = page.fixed(jobs, capacity, order, delta)
            if candidate.cost < incumbent.cost:
                return candidate
    return incumbent


def _linear_return(jobs, capacity, delta):
    """Return-2 with the linear leaf bound, isolated from other planners."""
    # ReturnEvaluator adds the return nomination to the same two-step search.
    # Using its public choose method avoids globally patching lower_bound.
    due = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    initial = page.fixed(jobs, capacity, due, delta)
    if initial.cost == 0:
        return initial
    state = time_solver.ReturnEvaluator(jobs, capacity, delta)
    order = []
    for _ in jobs:
        i = state.choose("linear", 2)
        state.commit(i)
        order.append(i)
    return page.fixed(jobs, capacity, order, delta)


def decide(name, jobs, capacity, delta):
    """Return the original policies.Decision, including read gates."""
    policy(name)
    if name in _NATIVE:
        return policies.decide(name, jobs, capacity, delta)
    if name == "EDD-Exact":
        return policies.decide("D", jobs, capacity, delta)

    if name == "MDD-Guard":
        plan = _guard(jobs, capacity, delta)
    elif name.endswith(" / Linear"):
        plan = _linear_return(jobs, capacity, delta)
        if name == "Head-W3 / Linear":
            plan = search.repair(jobs, capacity, delta, plan, head_only=True)
    elif name == "Ours + Head":
        seed = time_solver.solve_method("Ours", jobs, capacity, delta)
        plan = search.repair(jobs, capacity, delta, seed, head_only=True)
    elif name in catalog.REFINE:
        plan = search.solve(name, jobs, capacity, delta)
    else:
        plan = time_solver.solve_method(name.removesuffix(" + JIT0"), jobs, capacity, delta)

    delay = (0,) * len(jobs)
    if name.endswith(" + JIT0") and plan.cost == 0:
        delay = tuple(max(0, w - (n - r) * delta) for n, r, w, _ in jobs)
    return policies.Decision(plan.order, plan.keep, delay)
