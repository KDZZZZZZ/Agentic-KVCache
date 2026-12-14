"""Verify the in-forward storage drain and actual retired-page consumption."""
from bisect import bisect_left

from p3b_scale.demand.verify_owner import require


def audit_progress(engine):
    enabled = [e for e in engine if e["event"] == "p3b_progress_ready"]
    require(len(enabled) == 1 and enabled[0]["stride"] == 4, "Missing decoder polling")
    retired: set[str] = set()
    seen: dict[int, int] = {}
    issues: dict[int, int] = {}
    published: dict[int, int] = {}
    polls: list[tuple[int, int]] = []
    retired_pages = live_pages = 0
    for e in engine:
        kind = e["event"]
        if kind == "p3b_retire":
            retired.add(e["sid"])
        elif kind == "p3b_host_evict":
            actual = 0
            for victim in e["victims"]:
                require(victim["retired"] == (victim["sid"] in retired), "Incorrect retirement label")
                if victim["retired"]:
                    actual += (victim["end_token"] - victim["start_token"]) // 64
            free = e["freed_pages"]
            require(0 <= actual == e["retired_freed_pages"] <= free
                    and e["retired_bypass_pages"] == 0 and e["retired_available_pages"] >= 0
                    and actual >= min(free, e["retired_available_pages"]), "Bypassed an eligible retired page")
            retired_pages += actual
            live_pages += free - actual
        elif kind == "p3b_owner_poll":
            require(0 <= e["start_ns"] <= e["at_ns"] and (not polls or e["start_ns"] >= polls[-1][1]),
                    "Overlapping or invalid owner polls")
            polls.append((e["start_ns"], e["at_ns"]))
        elif kind in ("p3b_query_seen", "p3b_issue", "p3b_publish"):
            key = e["op_id"]
            if kind == "p3b_query_seen":
                require(key not in seen, "Duplicate storage lookup")
                seen[key] = e["at_ns"]
            elif kind == "p3b_issue":
                require(key in seen and seen[key] <= e["at_ns"] and key not in issues, "Unmatched storage issue")
                issues[key] = e["at_ns"]
            else:
                require(key in issues and issues[key] <= e["at_ns"] and key not in published,
                        "Unmatched host publication")
                published[key] = e["at_ns"]
    ends = [end for _, end in polls]

    def inside(stamp):
        index = bisect_left(ends, stamp)
        return index < len(polls) and polls[index][0] <= stamp

    return dict(owner_progress=True, retired_pages_freed=retired_pages, live_pages_freed=live_pages,
                owner_polls=len(polls), owner_poll_issues=sum(map(inside, issues.values())),
                owner_poll_publications=sum(map(inside, published.values())),
                publication_events=len(published), lookup_events=len(seen))
