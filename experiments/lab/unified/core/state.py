"""Integer microseconds and pages, private prefix keys, one read lane."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RequestState:
    key: str
    pages: int
    due: int
    estimate: int
    host: int = 0
    gpu: int = 0
    host_locked: int = 0
    gpu_locked: int = 0
    touched: int = 0
    phase: str = "waiting"
    turn: int = 0

    @property
    def covered(self):
        return max(self.host, self.gpu)

    @property
    def ready(self):
        return self.covered == self.pages


@dataclass(frozen=True, slots=True)
class TierState:
    capacity: int
    resident: int
    locked: int
    evictable: int
    reserved: int = 0
    releasing: int = 0
    dma: int = 0
    write_reserved: int = 0

    @property
    def free(self):
        # Pending release and native DMA remain charged to the allocator.
        return self.capacity - self.resident - self.reserved - self.write_reserved


@dataclass(frozen=True, slots=True)
class Read:
    ticket: int
    key: str
    start: int
    count: int
    demand: bool
    version: int
    turn: int


@dataclass(frozen=True, slots=True)
class Reservation:
    key: str
    count: int
    version: int
    kind: str


def record(o):
    return [getattr(o, f) for f in o.__slots__]


@dataclass(frozen=True, slots=True)
class Snapshot:
    now: int
    version: int
    requests: tuple[RequestState, ...]
    gpu: TierState
    host: TierState
    storage: TierState
    page_us: int
    batch: int
    inflight_reads: tuple[Read, ...] = ()
    reservations: tuple[Reservation, ...] = ()
    # Absolute non-displaceable L2 prefix per key, excluding revocable
    # policy locks. None identifies archived snapshots without this view.
    host_floors: tuple[tuple[str, int], ...] | None = None
    spare_pages: int = 0
    prefetched: tuple[str, ...] = ()

    @property
    def pending(self):
        return tuple(r for r in self.requests if r.phase == "waiting")

    def returned(self, row):
        return row.due <= self.now

    def encode(self):
        data = dict(now=self.now, version=self.version, requests=list(map(record, self.requests)),
                    gpu=record(self.gpu), host=record(self.host), storage=record(self.storage),
                    page_us=self.page_us, batch=self.batch, inflight_reads=list(map(record, self.inflight_reads)),
                    reservations=list(map(record, self.reservations)))
        if self.host_floors is not None:
            data["host_floors"] = [list(pair) for pair in self.host_floors]
            data["spare_pages"] = self.spare_pages
        if self.prefetched:
            data["prefetched"] = list(self.prefetched)
        return data

    @classmethod
    def decode(cls, d) -> "Snapshot":
        return cls(d["now"], d["version"], tuple(RequestState(*r) for r in d["requests"]),
                   TierState(*d["gpu"]), TierState(*d["host"]), TierState(*d["storage"]),
                   d["page_us"], d["batch"], tuple(Read(*r) for r in d["inflight_reads"]),
                   tuple(Reservation(*r) for r in d["reservations"]),
                   tuple((k, n) for k, n in d["host_floors"]) if "host_floors" in d else None,
                   d.get("spare_pages", 0), tuple(d.get("prefetched", ())))
