"""The two queue heads from the supplied dispatch_contract, in planner order."""

from collections import Counter, deque

MODES = ("base", "plan", "mdd")


def prefer_prefetch(demand_pages, prefetch_pages, wait, delta):
    """Strict two-job improvement. Keep demand first on equality."""
    return max(wait, prefetch_pages * delta) < demand_pages * delta


class Dispatch:
    """Count attempts, including refusals. Never change the planner's order."""

    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.counts = Counter(
            dict.fromkeys(
                (
                    "attempts",
                    "conflicts",
                    "inversions",
                    "changed_vs_base",
                    "changed_vs_plan",
                ),
                0,
            )
        )

    def offers(self, eligible, returned, wait, misses, delta):
        """After a refusal, compare the next pair. Stop at the first acceptance."""
        ready: deque[tuple[int, object]] = deque()
        later: deque[tuple[int, object]] = deque()
        for pos, key in enumerate(eligible):
            (ready if returned(key) else later).append((pos, key))
        while ready or later:
            plan_later = not ready or (bool(later) and later[0][0] < ready[0][0])
            give_later = not ready
            self.counts["attempts"] += 1
            if ready and later:
                self.counts["conflicts"] += 1
                self.counts["inversions"] += plan_later
                if self.mode == "mdd":
                    a, b = ready[0][1], later[0][1]
                    give_later = prefer_prefetch(misses(a), misses(b), wait(b), delta)
                elif self.mode == "plan":
                    give_later = plan_later
                self.counts["changed_vs_base"] += give_later
                self.counts["changed_vs_plan"] += give_later != plan_later
            yield (later if give_later else ready).popleft()[1]
