"""Single-rank P3b control transport and cooperative HiCache progress."""
import asyncio
from threading import get_ident
from time import monotonic_ns


class ControlReplies:
    """Route independent KV commands by the UUID echoed by the scheduler.

    Only the tokenizer issues commands. The same scheduler thread still
    executes them in receive order. Other control families retain fan-out.
    """
    def __init__(self, send, fan_out):
        self.set_fan_out(fan_out)
        self.send = send
        self.pending: dict[str, asyncio.Future] = {}
        self.capacity = asyncio.Semaphore(8)

    def set_fan_out(self, fan_out, *, live_senders=None):
        if fan_out != 1 or live_senders not in (None, 1):
            raise ValueError("P3b KV commands require one scheduler")

    async def __call__(self, obj):
        key = obj.request_id
        async with self.capacity:
            if not key or key in self.pending:
                raise ValueError("Missing or duplicate KV command ID")
            reply = asyncio.get_running_loop().create_future()
            self.pending[key] = reply
            try:
                sent = self.send(obj)
                if asyncio.isfuture(sent):
                    await sent
                return [await reply]
            finally:
                del self.pending[key]

    def handle_recv(self, obj, *, sender=None):
        if sender not in (None, 0):
            raise ValueError("Unexpected KV command sender")
        future = self.pending.get(obj.request_id)
        if future is not None and not future.done():
            future.set_result(obj)


class OwnerPoll:
    """Run the normal storage drain between decoder layers on the owning thread."""
    def __init__(self, cache):
        self.cache = cache
        self.owner = get_ident()
        self.seen = False

    def __call__(self, module, args, output):
        cache = self.cache
        state = getattr(cache, "_p3b_demand", None)
        if state is None:
            return
        if get_ident() != self.owner:
            raise RuntimeError("HiCache poll off the scheduler thread")
        if not self.seen:
            self.seen = True
            state.emit("p3b_progress_ready", stride=4)
        cc = cache.cache_controller
        hits, acks = cc.prefetch_hit_queue.qsize(), cc.ack_prefetch_queue.qsize()
        if not hits and not acks:
            if not cc.prefetch_buffer.empty() or not any(
                getattr(info.operation, "host_allocation_deferred", None) == "io"
                for info in cache.ongoing_prefetch.values()
            ):
                return
        start = monotonic_ns()
        cache.drain_storage_control_queues()
        state.emit("p3b_owner_poll", start_ns=start, hits=hits, acks=acks)


def attach(scheduler):
    # This runtime is restricted to eager Qwen2, single rank, no overlap.
    from sglang.srt.runtime_context import get_parallel
    parallel = get_parallel()
    cache = scheduler.tree_cache
    if (scheduler.enable_overlap or parallel.tp_size != 1 or parallel.pp_size != 1
            or parallel.num_dp_ranks != 1 or cache.host_memory_mode != "cache"):
        raise RuntimeError("Unsupported P3b progress configuration")
    layers = scheduler.tp_worker.model_runner.model.model.layers
    poll = OwnerPoll(cache)
    for i in range(3, len(layers), 4):
        layers[i].register_forward_hook(poll)
