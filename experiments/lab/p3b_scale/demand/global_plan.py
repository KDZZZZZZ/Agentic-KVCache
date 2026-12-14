"""Project a pending-wave P1 plan onto the reads the owner can issue now."""


def choose(decide, policy, sids, jobs, cap, delta, ids, demand, initial_order):
    """Return operation indices, session-aligned keep counts and session indices.

    Both index spaces follow the caller's input order. Missing operations stay
    in the planning snapshot and keep their retention decisions.
    """
    sessions = {sid: i for i, sid in enumerate(sids)}
    operations = {sid: i for i, sid in enumerate(ids)}
    if len(sessions) != len(sids) or len(sids) != len(jobs):
        raise ValueError("Ambiguous or incomplete session snapshot")
    if len(operations) != len(ids) or not operations.keys() <= sessions.keys():
        raise ValueError("Duplicate or unobserved operation")
    if len(ids) != len(demand) or any(type(value) is not bool for value in demand):
        raise ValueError("Missing or invalid demand flags")

    if policy == "Ours":
        plan = decide(policy, jobs, cap, delta)
        full_order, keep = list(plan.order), list(plan.keep)
        if (len(full_order) != len(sids) or set(full_order) != set(range(len(sids)))
                or any(type(i) is not int for i in full_order)
                or len(keep) != len(sids)
                or any(type(k) is not int or not 0 <= k <= job[1] for k, job in zip(keep, jobs))):
            raise ValueError("Invalid pending plan")
    elif policy == "MDD-Base":
        # Single-turn P1 keeps its opening order. A later GPU miss absent
        # at opening joins the tail in original registration order.
        if initial_order is None or len(set(initial_order)) != len(initial_order):
            raise ValueError("Missing or ambiguous opening order")
        full_order = [sessions[sid] for sid in initial_order if sid in sessions]
        ranked = set(full_order)
        full_order.extend(i for i in range(len(sids)) if i not in ranked)
        keep = [0] * len(sids)
    else:
        raise ValueError(f"Unsupported global policy {policy!r}")

    order = [operations[sids[i]] for i in full_order if sids[i] in operations]
    if policy == "MDD-Base":
        # Same stable partition as simulator.simulate with respect_order off.
        order.sort(key=lambda i: not demand[i])
    return order, keep, full_order
