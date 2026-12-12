"""Independent physical integer-time CP-SAT model. No scheduler imports."""

from fractions import Fraction
from math import lcm

from ortools.sat.python import cp_model


def model_optimum(jobs, capacity, delta, *, order=None, component=None,
                  kept_total=None, keep=None, latest=None, limit=4.0):
    """Optimize total extra wait, or one request's start, over page decisions."""
    scale = lcm(Fraction(delta).denominator,
                *(Fraction(t).denominator for _, _, w, u in jobs for t in (w, u)))
    ticks = [(n, r, int(w * scale), int(u * scale)) for n, r, w, u in jobs]
    dt = int(delta * scale)
    # Left-shifting a feasible event schedule removes idle time except for
    # tool/hold waits. This also bounds fixed-retention feasible schedules.
    horizon = max(w for _, _, w, _ in ticks) + sum(n * dt + u for n, _, _, u in ticks)
    model = cp_model.CpModel()
    starts = [model.new_int_var(w, horizon - u, f"a_{i}") for i, (_, _, w, u) in enumerate(ticks)]
    lane, occupants, retention, all_reservations = [], [], [], []
    if order is not None:
        for i, j in zip(order, order[1:]):
            model.add(starts[i] <= starts[j])
    if latest is not None:
        for start, end in zip(starts, latest, strict=True):
            model.add(start <= int(end * scale))
    for i, (n, r, _, u) in enumerate(ticks):
        release = starts[i] + u
        bits, reservations = [], []
        previous_ready = 0
        for j in range(n):
            hot = model.new_bool_var(f"hot_{i}_{j}")
            if j >= r:
                model.add(hot == 0)
            if j:
                model.add(hot <= bits[-1])
            bits.append(hot)
            reserve = model.new_int_var(0, horizon, f"reserve_{i}_{j}")
            ready = model.new_int_var(0, horizon, f"ready_{i}_{j}")
            model.add(reserve == 0).only_enforce_if(hot)
            model.add(ready == 0).only_enforce_if(hot)
            # A kept prefix exists at t=0. A cold page takes a slot at the
            # beginning of its read. Both hold it through the use phase.
            lane.append(model.new_optional_interval_var(reserve, dt, ready, ~hot, f"read_{i}_{j}"))
            length = model.new_int_var(0, horizon, f"length_{i}_{j}")
            occupants.append(model.new_interval_var(reserve, length, release, f"slot_{i}_{j}"))
            model.add(reserve >= previous_ready)
            model.add(ready <= starts[i])
            previous_ready = ready
            reservations.append(reserve)
        if keep is not None:
            model.add(sum(bits) == keep[i])
        retention.append(bits)
        all_reservations.append(reservations)
    if kept_total is not None:
        model.add(sum(bit for bits in retention for bit in bits) == kept_total)
    model.add_no_overlap(lane)
    model.add_cumulative(occupants, [1] * len(occupants), capacity)
    objective = starts[component] if component is not None else sum(starts) - sum(j[2] for j in ticks)
    model.minimize(objective)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 321
    solver.parameters.max_time_in_seconds = limit
    status = solver.solve(model)
    result = {"status": solver.status_name(status), "scale": scale,
              "wall_s": solver.wall_time, "branches": solver.num_branches}
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return result
    result["objective_ticks"] = solver.value(objective)
    result["lower_bound_ticks"] = solver.best_objective_bound
    result["starts_ticks"] = [solver.value(v) for v in starts]
    result["keep"] = [sum(solver.value(b) for b in bits) for bits in retention]
    reservations = [[solver.value(v) for v in row] for row in all_reservations]
    # Check the physical witness independently of the interval constraints.
    reads, events = [], []
    for i, (n, r, w, u) in enumerate(ticks):
        a, k = result["starts_ticks"][i], result["keep"][i]
        assert 0 <= k <= r and a >= w
        last_ready = 0
        for j, when in enumerate(reservations[i]):
            if j < k:
                assert when == 0
            else:
                assert when >= last_ready and when + dt <= a
                reads.append((when, when + dt))
                last_ready = when + dt
            if when < a + u:
                events.extend([(when, 1), (a + u, -1)])
    reads.sort()
    assert all(finish <= nxt for (_, finish), (nxt, _) in zip(reads, reads[1:]))
    occupancy = 0
    for _, change in sorted(events):
        occupancy += change
        assert 0 <= occupancy <= capacity
    assert not occupancy
    if order is not None:
        assert all(result["starts_ticks"][i] <= result["starts_ticks"][j] for i, j in zip(order, order[1:]))
    return result
