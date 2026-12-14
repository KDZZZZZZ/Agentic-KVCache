"""Map client completion receipts to the next suspension on the scheduler thread."""
from unified.core.state import RequestState
from unified.protocols.copilot import PAGE
from .chain_client import listen, receipts


class Chain:
    def __init__(self, group, dest):
        self.sessions = {r["key"]: r for r in group["sessions"]}
        self.lookup = {f"chain-{k}-{t}": (k, t) for k in self.sessions for t in range(group["turns"] + 1)}
        self.channel = listen(dest)
        self.pending = {}
        self.expected = set()
        # Bound newly generated pages awaiting backup independently of policy.
        self.window = group["gpu"] // 2
        self.writing = {}

    def initial(self):
        # Fixed identities for stateful policies. No future pages or gaps in snapshots.
        return tuple(RequestState(k, 1, 0, 0, phase="idle") for k in self.sessions)

    def growth(self, key, turn):
        r = self.sessions[key]
        old = r["targets"][turn - 1] if turn else 0
        return len(r["inputs"][turn]) // PAGE - old

    def allow(self, key, turn, state):
        pages = self.growth(key, turn)
        if not pages:
            return True
        return state.capacity.request(key, turn, pages, "write", commit=False,
                                      allowed=state.backend.write_reserved + pages <= self.window)

    def admitted(self, key, turn, state):
        if pages := self.growth(key, turn):
            backend = state.backend
            if not state.capacity.request(key, turn, pages, "write", allowed=backend.write_reserved + pages <= self.window):
                raise RuntimeError("write capacity changed during admission")
            tokens = self.sessions[key]["inputs"][turn]
            self.writing[key] = (pages, backend.prefix(key, tokens[:len(tokens)//PAGE*PAGE]))
            backend.write_reserved += pages

    def reconcile(self, backend):
        # SGLang can checkpoint while decoding. Host indices already count
        # against the allocator even before their DMA is acknowledged.
        for k, (remaining, prefix) in tuple(self.writing.items()):
            extent = max((end for _, end, node in backend.path(k, prefix)
                          if node.component_data[0].host_value is not None), default=0)
            pending = min(remaining, len(prefix) // PAGE - extent)
            backend.write_reserved -= remaining - pending
            self.writing[k] = pending, prefix

    def release(self, key, backend):
        if key in self.writing:
            backend.write_reserved -= self.writing.pop(key)[0]

    def register(self, state, now, anchor):
        b = state.backend
        self.reconcile(b)
        for k, t, finished in receipts(self.channel):
            if k in self.pending or state.rows[k].turn != t or finished < anchor:
                raise ValueError("duplicate or stale client completion")
            self.pending[k] = finished - anchor

        for k, finished in tuple(self.pending.items()):
            row = state.rows[k]
            if row.phase != "idle" or now < finished:
                continue
            del self.pending[k]
            r = self.sessions[k]
            pages = r["targets"][row.turn]
            b.set_prefix(k, b.prefix(k, r["inputs"][row.turn][:pages * b.page]))
            self.expected.update(b.hashes[k])
            due = finished + r["gaps"][row.turn]
            state.resume_turn(k, due, r["estimate"], pages=pages, now=now)

    def drained(self, backend):
        # Native backup locks protect live copies until the file acknowledgement.
        # Count all branches, including old suffixes, outside the measured return path.
        if backend.transfers_pending():
            return False
        found = backend.controller.storage_backend.batch_exists(sorted(self.expected))
        if found != len(self.expected) or self.writing or self.pending or backend.write_reserved:
            raise RuntimeError(f"incomplete write-through: verified {found}/{len(self.expected)}")
        return True
