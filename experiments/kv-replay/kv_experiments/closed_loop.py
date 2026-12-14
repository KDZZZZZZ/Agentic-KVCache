"""Opt-in paired soft replay for ordered planners, preserving the locked simulator.

The event order and accounting mirror simulator.simulate. The feedback rules
operate only on current pending requests, past completions and elapsed uses.
Times are integer microseconds. The one serial lane reserves space at issue.
"""
from math import inf
from statistics import median_low
from time import perf_counter_ns

from policies import decide
from simulator import warm


def read_head(eligible, due, now, n, hot, priority, capacity, pending, protect, order, refusals):
    """Preserve the planned order within each urgency class.

    A speculative head delays each waiting demand by its remaining read time.
    A demand first can delay the speculative head by at most one demand read.
    Compare these two local costs, retaining the plan on an exact tie.
    """
    first = eligible[0]
    if priority == "plan" or due[first] <= now or (priority == "adaptive" and refusals):
        return first
    waiting = [i for i in eligible if due[i] <= now]
    if not waiting:
        return first
    head = waiting[0]
    if priority == "demand":
        return head
    need = n[head] - hot[head]
    # Stay with the plan under pressure. The quarter-capacity limit is a
    # conservative heuristic, not a bound on the resulting closed-loop cost.
    if (len(waiting) * (n[first] - hot[first]) <= need
            or 4 * sum(n[v] - hot[v] for v in pending) > capacity):
        return first
    surplus = capacity - sum(hot) + sum(
        hot[v] - protect[v] for v in order[order.index(head) + 1:] if v in pending
    )
    return head if surplus >= need else first


class HoldHistory:
    """Raise an estimate only for persistent underestimation during a stall.

    Past observations are normalized by their own calibration. Active uses
    contribute only elapsed-time lower bounds. Do not rescale the whole cohort.
    """

    def __init__(self, count):
        self.samples: list[list[float]] = [[] for _ in range(count)]
        self.started: dict[int, tuple[int, int]] = {}

    def start(self, i, now, estimate):
        self.started[i] = now, max(1, estimate)

    def release(self, i, now):
        start, estimate = self.started.pop(i)
        history = self.samples[i]
        history.append((now - start) / estimate)
        del history[:-3]

    def correct(self, now, pending, jobs, unlocked):
        if not any(now - start >= 2 * estimate for start, estimate in self.started.values()):
            return jobs
        corrected = []
        for i, (size, hot, due, estimate) in zip(pending, jobs):
            history = self.samples[i]
            if size > unlocked and due == 0 and len(history) >= 2 and median_low(history) >= 2:
                estimate = round(estimate * min(4, median_low(history)))
            corrected.append((size, hot, due, estimate))
        return corrected


def growth_drops(i, pending, n, hot, due, now, delta, lane):
    """Make room for just-produced KV if its missing suffix risks a late read.

    Reclaim from later deadlines with spare cumulative read slots. Count
    outstanding lane work once and never touch its owner. The current growth
    is admitted directly from the producer, not read back from storage.
    """
    clock = lane[0] if lane else now
    if (n[i] - hot[i]) * delta <= due[i] - clock:
        return {}
    slack = []
    for v in sorted(pending, key=lambda v: (due[v], v)):
        if v == i:
            continue
        reserved = lane[2] if lane and lane[1] == v else 0
        clock += (n[v] - hot[v] - reserved) * delta
        if due[v] > due[i]:
            slack.append((v, (due[v] - clock) // delta))
    # Worst suffix slack bounds the read debt introduced by swapping a
    # resident page. Count the full generated suffix before issuing a swap.
    missing = n[i] - hot[i]
    drops = {}
    budget = missing
    for v, slots in reversed(slack):
        budget = min(budget, slots)
        if budget <= 0:
            break
        if lane and lane[1] == v:
            continue
        take = min(hot[v], budget)
        if take:
            drops[v] = take
            budget -= take
    # Partial swaps would leave residual read debt for i that is not in clock.
    return drops if sum(drops.values()) == missing else {}


def simulate(traces, capacity, delta, policy, batch=1, mode="soft", initial=None,
             actions=False, profile="paired", *, refresh_on_return=None,
             respect_order=None, trace_plans=False, demand_priority=None,
             adaptive_hold=False, growth_admission=False):
    """Use explicit controls. None retains the original coupled default."""
    if (delta <= 0 or batch < 0 or mode != "soft" or profile != "paired"
            or policy not in ("Ours", "Marginal", "MDD-Exact", "E")):
        raise ValueError("closed loop requires paired soft ordered replay")
    if refresh_on_return is None:
        refresh_on_return = policy == "Ours"
    if respect_order is None:
        respect_order = policy == "Ours"
    if demand_priority is None:
        demand_priority = "plan" if respect_order else "demand"
    if demand_priority not in ("plan", "demand", "adaptive"):
        raise ValueError("unknown demand_priority")
    if not all(isinstance(flag, bool) for flag in
               (refresh_on_return, respect_order, adaptive_hold, growth_admission)):
        raise ValueError("execution switches must be boolean")
    replay_start = perf_counter_ns()
    ids = range(len(traces))
    turn = [0] * len(ids)
    n = [seq[0].pages for seq in traces]
    if any(t.pages > capacity or t.pages <= 0 for seq in traces for t in seq):
        raise ValueError("individual request cannot fit")
    hot = warm(n, capacity) if initial is None else list(initial)
    assert len(hot) == len(ids) and sum(hot) <= capacity and all(0 <= h <= x for h, x in zip(hot, n))
    due = [seq[0].gap for seq in traces]
    ends = [inf] * len(ids)
    done = [False] * len(ids)
    protect = [0] * len(ids)
    touched = [i - len(ids) for i in ids]
    gate = [0] * len(ids)
    hinted = [False] * len(ids)
    order: list[int] = []
    lane: tuple[int, int, int] | None = None
    now = 0
    dirty = True
    closed = any(len(seq) > 1 for seq in traces)
    history = HoldHistory(len(ids)) if adaptive_hold else None
    plan_times = []
    tried_now: set[int] = set()
    attempt_time = None
    waits, completed, log = [], [], []
    reads = evicted = override = replanned = plan_ns = refusals = peak = 0
    last_check = -1
    return_replans = denials = promotions = admitted = corrected = feedback_ns = 0

    def record(event, i, **kw):
        if actions:
            log.append(dict(at=now, event=event, i=i, turn=turn[i], **kw))

    while not all(done):
        if now != attempt_time:
            tried_now.clear()
            attempt_time = now
        if lane and lane[0] == now:
            _, i, k = lane
            hot[i] += k
            lane = None
            touched[i] = now
            if hot[i] == n[i]:
                hinted[i] = True
            record("read_complete", i, pages=k)
        while replanned:
            changed = False
            for i in ids:
                if not done[i] and ends[i] == inf and due[i] <= now and hot[i] == n[i]:
                    waits.append(now - due[i])
                    record("resume", i, due=due[i], resident=hot[i])
                    if history:
                        history.start(i, now, traces[i][turn[i]].estimate)
                    ends[i] = now + traces[i][turn[i]].use
                    changed = True
            for i in ids:
                if not done[i] and ends[i] <= now:
                    record("release", i, pages=hot[i])
                    if history:
                        history.release(i, now)
                    turn[i] += 1
                    ends[i] = inf
                    touched[i] = now
                    protect[i] = 0
                    if turn[i] == len(traces[i]):
                        done[i] = True
                        hot[i] = 0
                        completed.append(now)
                    else:
                        nxt = traces[i][turn[i]]
                        n[i] = nxt.pages
                        reserved = lane[2] if lane else 0
                        free = capacity - sum(hot) - reserved
                        hot[i] = min(n[i], hot[i] + free)
                        due[i] = now + nxt.gap
                        if growth_admission and hot[i] < n[i]:
                            start = perf_counter_ns()
                            suspended = [v for v in ids if not done[v] and ends[v] == inf]
                            drops = growth_drops(i, suspended, n, hot, due, now, delta, lane)
                            feedback_ns += perf_counter_ns() - start
                            for v, drop in drops.items():
                                hot[v] -= drop
                                override += max(0, protect[v] - hot[v])
                                protect[v] = min(protect[v], hot[v])
                                hot[i] += drop
                                admitted += drop
                                evicted += drop
                                record("evict", v, pages=drop, growth_for=i)
                        record("tool_wait", i, deadline=due[i], resident=hot[i])
                    changed = True
                    hinted = [False] * len(ids)
                    dirty = dirty or closed
            if not changed:
                break
        if all(done):
            break
        pending = [i for i in ids if not done[i] and ends[i] == inf]
        if refresh_on_return and lane is None and pending:
            if not dirty and now > last_check:
                arrivals = tuple(i for i in pending if last_check < due[i] <= now and hot[i] < n[i])
                if arrivals:
                    dirty = True
                    return_replans += 1
                    record("refresh", arrivals[0], arrivals=arrivals)
            last_check = now
        if dirty and lane is None and pending:
            jobs = [(n[i], hot[i], max(0, due[i] - now), traces[i][turn[i]].estimate) for i in pending]
            active = sum(hot[i] for i in ids if ends[i] != inf)
            planning_cap = max(max(j[0] for j in jobs), sum(j[1] for j in jobs), capacity - active)
            started = perf_counter_ns()
            if history:
                updated = history.correct(now, pending, jobs, capacity - active)
                corrected += sum(a != b for a, b in zip(jobs, updated))
                jobs = updated
            p = decide(policy, jobs, planning_cap, delta)
            duration_ns = perf_counter_ns() - started
            plan_ns += duration_ns
            replanned += 1
            plan_times.append(duration_ns)
            order = [pending[j] for j in p.order]
            if trace_plans:
                record("plan", order[0], pending=pending, jobs=jobs, cap=planning_cap, order=order, keep=p.keep)
            for j, i in enumerate(pending):
                protect[i] = p.keep[j]
                gate[i] = now + p.delay[j]
                hinted[i] = False
            dirty = False
            if any(due[i] <= now and hot[i] == n[i] for i in pending):
                continue
        future = [t for i, t in enumerate(ends) if not done[i] and now < t < inf]
        future.extend(due[i] for i in pending if due[i] > now)
        if lane:
            future.append(lane[0])
        else:
            waiting = set(pending)
            eligible = [i for i in order if i in waiting and hot[i] < n[i] and i not in tried_now
                        and (due[i] <= now or (gate[i] <= now and not hinted[i]))]
            future.extend(gate[i] for i in pending if gate[i] > now and hot[i] < n[i])
            if eligible:
                start = perf_counter_ns()
                i = read_head(eligible, due, now, n, hot, demand_priority,
                              capacity, waiting, protect, order, refusals)
                feedback_ns += perf_counter_ns() - start
                need = n[i] - hot[i]
                free = capacity - sum(hot)
                k = min(batch or need, need)
                earlier = set(order[:order.index(i)]) if respect_order else set()
                victims = [v for v in reversed(order)
                           if v in waiting and v != i and hot[v] > protect[v] and v not in earlier]
                victims.sort(key=lambda v: (touched[v], v))
                # A single completed page can change the adaptive pressure test.
                if batch == 1 and free > 1 and demand_priority != "adaptive":
                    until = min(future, default=inf)
                    k = min(need, free, max(1, (until - now) // delta) if until < inf else need)
                shortfall = k - free - sum(hot[v] - protect[v] for v in victims)
                if shortfall > 0 and (not future or due[i] <= now):
                    for v in sorted(order, key=lambda v: (touched[v], v)):
                        if v not in earlier and v != i and v in waiting and protect[v]:
                            count = min(shortfall, protect[v])
                            override += count
                            protect[v] -= count
                            shortfall -= count
                            if v not in victims:
                                victims.append(v)
                            if shortfall <= 0:
                                break
                if shortfall <= 0:
                    left = max(0, k - free)
                    for v in victims:
                        take = min(left, hot[v] - protect[v])
                        left -= take
                        if take:
                            hot[v] -= take
                            evicted += take
                            record("evict", v, pages=take)
                        if not left:
                            break
                    assert not left
                    if i != eligible[0]:
                        promotions += 1
                    lane = (now + k * delta, i, k)
                    reads += k
                    record("read_start", i, pages=k)
                    future.append(lane[0])
                else:
                    refusals += 1
                    tried_now.add(i)
                    record("read_denied", i, free=free, wanted=k)
                    if any(v != i for v in eligible):
                        future.append(now)
                    if due[i] > now:
                        denials += 1
                        hinted[i] = True
        if not future:
            raise RuntimeError(("replay deadlock", policy, n, hot, protect, due, ends, now))
        reserved = sum(hot) + (lane[2] if lane else 0)
        assert reserved <= capacity
        peak = max(peak, reserved)
        now = int(min(future))
    assert len(waits) == sum(map(len, traces))
    ordered = sorted(waits)
    total = len(waits)
    return dict(J_us=sum(waits), mean_us=sum(waits) / total,
                p95_us=ordered[(95 * total + 99) // 100 - 1], max_us=max(waits),
                zeros=waits.count(0), recoveries=total, read_pages=reads, evicted_pages=evicted,
                peak_pages=peak, overridden_pages=override, capacity_refusals=refusals,
                replans=replanned, plan_cpu_ms=plan_ns / 1e6, makespan_us=max(completed),
                sum_jct_us=sum(completed), hint_denials=denials, events=log,
                return_replans=return_replans, p50_us=ordered[(50 * total + 99) // 100 - 1],
                p99_us=ordered[(99 * total + 99) // 100 - 1],
                plan_p95_us=sorted(plan_times)[(95 * len(plan_times) + 99) // 100 - 1] / 1000,
                replay_wall_ms=(perf_counter_ns() - replay_start) / 1e6,
                demand_promotions=promotions, growth_admitted_pages=admitted,
                hold_corrections=corrected, feedback_cpu_ms=feedback_ns / 1e6)
