"""The final prefix scheduler and its matched immediate-cost ablation."""
import sys
from pathlib import Path

PREFIX_STUDY = Path(__file__).resolve().parents[2] / 'prefix-study'
if str(PREFIX_STUDY) not in sys.path:
    sys.path.insert(0, str(PREFIX_STUDY))

from prefix_solver import PrefixEvaluator, page, solve_with_prefixes


class ImmediateCost(PrefixEvaluator):
    def _suffix_score(self, i, candidate):
        # F(prefix) is constant at this choice, so F(prefix+i) ranks by delta.
        return candidate.cost


def solve_marginal(jobs, capacity, delta):
    order = sorted(range(len(jobs)), key=lambda i: jobs[i][2])
    plan = page.fixed(jobs, capacity, order, delta)
    if plan.cost == 0:
        return plan
    state = ImmediateCost(jobs, capacity, delta)
    order = []
    for _ in jobs:
        chosen = state.choose_next(state.evaluate())
        state.commit(chosen)
        order.append(chosen)
    return page.fixed(jobs, capacity, order, delta)
