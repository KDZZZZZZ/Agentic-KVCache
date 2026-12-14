"""Independently reconstruct full-wave P1 decisions and their executable suborders."""
import json


def check(ok, message):
    if not ok:
        raise ValueError(message)


def replay(rank, policy, delta, decide):
    """The caller supplies the original Python planner and the verified opening MDD order."""
    whole = rank["global_plan"]
    sids, jobs = whole["sids"], list(map(tuple, whole["jobs"]))
    ids, ready = rank["ids"], rank["sids"]
    initial, demand = whole["initial"], whole["demand"]
    check(policy in ("Ours", "MDD-Base") and rank["policy"] == policy and rank["delta"] == delta
          and type(delta) is int and delta > 0 and rank["elapsed_ns"] >= 0
          and len(set(sids)) == len(sids) == len(jobs) >= 1
          and isinstance(initial, (list, tuple)) and len(set(initial)) == len(initial)
          and all(isinstance(s, str) and s for s in (*sids, *initial)),
          "Invalid global candidate set")
    check(len(ids) == len(set(ids)) == len(ready) == len(set(ready)) == len(demand) >= 1
          and set(ready) <= set(sids) and set(rank["residual_only"]) <= set(ids)
          and all(type(d) is bool for d in demand), "Invalid executable candidates")
    check(all(len(j) == 4 and all(type(x) is int and x >= 0 for x in j)
              and j[0] >= j[1] and j[0] > 0 for j in jobs), "Invalid global jobs")
    by_sid = dict(zip(sids, jobs))
    check(all(type(x) is int for j in rank["jobs"] for x in j)
          and [by_sid[s] for s in ready] == list(map(tuple, rank["jobs"]))
          and all(by_sid[s][0] > by_sid[s][1] for s in ready), "Read outside global snapshot")
    free, capacity, pool = rank["free"], rank["capacity"], rank["pool"]
    credit = rank.get("reclaimable", 0)
    leaves = rank.get("retired_leaves", [])
    check(all(type(k) is int and k > 0 and type(node) is int and sid not in by_sid
              for sid, node, k in leaves) and len(set(node for _, node, _ in leaves)) == len(leaves)
          and sum(k for _, _, k in leaves) == credit, "Invalid retired leaf credit")
    check(all(type(x) is int for x in (free, capacity, pool, credit)) and free >= 0 and
          max(sum(j[1] for j in jobs) + free + credit, max(j[0] for j in jobs)) == capacity <= pool,
          "Invalid global capacity")

    plan = decide("Ours", jobs, capacity, delta)
    opening = {sid: i for i, sid in enumerate(initial)}
    # Python's stable sort leaves sessions absent at opening in registration order.
    mdd = sorted(range(len(sids)), key=lambda i: opening.get(sids[i], len(opening)))
    full = list(plan.order) if policy == "Ours" else mdd
    keep = list(plan.keep) if policy == "Ours" else [0] * len(sids)
    keep_by_sid = dict(zip(sids, keep))
    check(whole["order"] == full and whole["keep"] == keep
          and rank["keep"] == [keep_by_sid[s] for s in ready]
          and all(type(i) is int for a in (whole["order"], whole["keep"], rank["order"], rank["keep"])
                  for i in a), "Global order or retention diverged from P1")

    def project(order, demand_first):
        priority = {sids[i]: k for k, i in enumerate(order)}
        return sorted(range(len(ready)), key=lambda i: (demand_first and not demand[i], priority[ready[i]]))

    ours, baseline = project(plan.order, False), project(mdd, True)
    if "yielded" in whole:
        # Independently replay the opt-in physical dispatch exception.
        # The full P1 permutation and resident prefixes above stay unchanged.
        head = ours[0]
        consumers = [i for i in ours if demand[i]]
        changed = False
        if consumers and not demand[head]:
            n, hot, due, _ = by_sid[ready[head]]
            demand_job = by_sid[ready[consumers[0]]]
            cost = demand_job[0] - demand_job[1]
            spare = free + credit + sum(j[1] for j in jobs) - sum(plan.keep)
            changed = (due < (n - hot) * delta and spare >= cost and cost < len(consumers) * (n - hot))
            if changed:
                ours.remove(consumers[0])
                ours.insert(0, consumers[0])
        check(whole["yielded"] is (changed and policy == "Ours"), "Conditional read yield drift")
    expected = ours if policy == "Ours" else baseline
    check(rank["order"] == expected and rank["ordered_sids"] == [ready[i] for i in expected],
          "Executable order diverged from projected P1")
    first = next(sids[i] for i in full if jobs[i][0] > jobs[i][1])
    return dict(ours_order=json.dumps(ours), mdd_order=json.dumps(baseline),
                ours_mdd_head_diff=ours[0] != baseline[0], ours_mdd_order_diff=ours != baseline,
                has_hot=any(j[1] > 0 for j in jobs), has_residual_only=bool(rank["residual_only"]),
                over_capacity=sum(j[0] for j in jobs) > capacity, global_candidates=len(jobs),
                future_candidates=sum(j[2] > 0 for j in jobs), projected_first=first in ready)
