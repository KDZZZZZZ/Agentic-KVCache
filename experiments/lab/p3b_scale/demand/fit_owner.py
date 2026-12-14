"""Owner-thread storage observations and one bounded backfill after NO_TOKEN."""


def status(cache, req):
    """A read-only admission hint. Never call check/pop, trigger a lookup, or claim residency."""
    handle = req.cache_request_handle
    if cache.linker is not None or cache._is_pp_ticketed(handle):
        return None
    retries = cache.storage_prefetch_retries
    if retries is not None and req.rid in retries._pending:
        return None
    reads = cache._native_storage_reads()
    if reads is not None:
        done = reads.demand_ready(handle)
        if done is not None:
            return done if reads.demands[handle].resume_tokens is None else None
    # An ordinary operation may still need cancellation or result settlement.
    return None if handle in cache.ongoing_prefetch else True


def footprint(req):
    # Public input length and requested output limit only. The native adder
    # computes the authoritative reservation, including locks and page rounding.
    return len(req.origin_input_ids) + req.sampling_params.max_new_tokens


class Probe:
    def __init__(self, emit):
        self.emit = emit
        self.previous: dict[str, bool | None] = {}
        self.tried: set[str] = set()
        self.offered = None

    def observe(self, cache, waiting, full):
        current = {req.rid: status(cache, req) for req in waiting}
        changes = [[rid, value] for rid, value in current.items()
                   if rid not in self.previous or self.previous[rid] is not value]
        self.previous = current
        if current:
            self.emit("p3b_fit_scan", full=bool(full), queued=len(current), changes=changes,
                      ready=sum(v is True for v in current.values()))

    def offer(self, cache, candidates, pos):
        head = candidates[pos]
        if self.offered is not None or head.rid in self.tried:
            return False
        size = footprint(head)
        eligible = (r for r in candidates[pos + 1:] if not r.output_ids and footprint(r) < size
                    and status(cache, r) is True)
        chosen = min(eligible, key=footprint, default=None)
        if chosen is None:
            return False
        self.tried.add(head.rid)
        self.offered = chosen
        # Only the temporary list is sliced. Native ownership and the permanent
        # waiting order are untouched. The next iteration reruns every gate.
        candidates[pos + 1:] = [chosen]
        self.emit("p3b_fit_offer", blocker=head.rid, candidate=chosen.rid,
                  blocked_tokens=size, candidate_tokens=footprint(chosen))
        return True

    def finish(self, selected):
        if self.offered is None:
            return
        self.emit("p3b_fit_result", candidate=self.offered.rid,
                  accepted=any(r is self.offered for r in selected))
        self.offered = None
