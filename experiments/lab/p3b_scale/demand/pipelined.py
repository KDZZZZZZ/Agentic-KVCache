"""Return a prefetch slot at native quiescence. Bound and drain registry ACKs separately."""
import asyncio
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from p3b_scale.demand import flight, guarded, refill, window  # noqa: E402


class ReceiptEngine:
    """Only the controller's prefetch path uses this wrapper, never inference."""
    def __init__(self, owner, engine):
        self.owner = owner
        self.engine = engine
        self.pending: dict[str, asyncio.Task] = {}
        self.error: Exception | None = None

    def __getattr__(self, key):
        return getattr(self.engine, key)

    def check(self):
        if self.error is not None:
            raise RuntimeError("Unsettled registry acknowledgement") from self.error

    async def acknowledge(self, msg):
        try:
            async with asyncio.timeout(window.TIMEOUT_US / 1e6):
                await self.engine.control("ack", message_id=msg)
            self.owner.emit("registry_ack_end", batch_message_id=msg)
        except (Exception, asyncio.CancelledError) as exc:
            self.error = self.error or (exc if isinstance(exc, Exception) else RuntimeError("ACK cancelled"))
            self.owner.e.uncertain = self.owner.stop = True
            self.owner.changed.set()
            self.owner.emit("registry_ack_failed", batch_message_id=msg, reason=type(exc).__name__)
        finally:
            del self.pending[msg]

    async def control(self, kind, **kwargs):
        if kind != "ack":
            if kind == "submit":
                self.check()
            return await self.engine.control(kind, **kwargs)
        # window._submit calls ack only after validating every terminal result.
        # Bound native registry pressure even if the server stops servicing ACKs.
        msg = kwargs["message_id"]
        while len(self.pending) >= flight.LIMIT:
            await asyncio.wait(self.pending.values(), return_when=asyncio.FIRST_COMPLETED)
        if msg in self.pending:
            raise ValueError("Duplicate acknowledgement")
        self.owner.emit("registry_ack_start", batch_message_id=msg)
        self.pending[msg] = asyncio.create_task(self.acknowledge(msg))

    async def drain(self):
        if self.pending:
            await asyncio.gather(*self.pending.values())
        self.check()


class Controller(flight.Controller):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.receipts = ReceiptEngine(self, self.e.engine)
        self.e.engine = self.receipts

    async def collect(self, drain=False):
        try:
            await super().collect(drain)
        finally:
            if drain:
                await self.receipts.drain()
        self.receipts.check()


def design(key):
    data = refill.design(key)
    data["registry_ack_limit"] = flight.LIMIT
    data["pipelined"] = flight.install.digest(Path(__file__))
    return data


def main():
    with (patch.object(flight, "Controller", Controller), patch.object(flight, "build", guarded.build),
          patch.object(flight, "design", design), patch.object(flight, "submit", refill.submit)):
        flight.main()


if __name__ == "__main__":
    main()
