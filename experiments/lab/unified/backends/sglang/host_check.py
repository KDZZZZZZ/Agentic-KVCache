"""Exercise real HiCache file, host pool, radix tree and read worker without CUDA.
Synthetic page contents. The test driver acknowledges admission and release.
"""
import argparse
import gc
from pathlib import Path
import tempfile
from types import SimpleNamespace as Obj
from unified.audit.metrics import require
from unified.audit.parity import parity
from unified.core.events import Recorder, events
from unified.core.state import Read
from unified.executor.scheduler import Scheduler
from unified.policies.fast import compile_kernel
from unified.policies.registry import policy
from unified.protocols.baseline import check_inputs, engine, environment, source_hashes
from unified.protocols.copilot import wave, requests, SIZES
from unified.protocols.trial import write
from .physical import Physical
from .prepare import verify


def fixture(cap, directory, sessions):
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.kv.plan import TreeSlot, TREE_TOKEN
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
    from sglang.srt.mem_cache.device_pool_info import KVBuffers, KVBufferLayout, MHABufferInfo
    from sglang.srt.mem_cache.hicache_storage import HiCacheFile, HiCacheStorageConfig, PoolName
    from sglang.srt.mem_cache.pool_host.group import HostPoolGroup, PoolEntry
    import torch

    # Inert L1. Only geometry and pointer tables are used in this check.
    device = Obj(device=torch.device("cpu"), page_size=64, size=256, available_size=lambda: 256)
    params = CacheInitParams(disable=False, req_to_token_pool=None, token_to_kv_pool_allocator=device,
                             page_size=64, tree_slots=(TreeSlot(component="FULL", family=TREE_TOKEN),))
    cache = UnifiedRadixCache(params)
    def layers():
        return tuple(torch.empty((320, 2, 128), dtype=torch.bfloat16) for _ in range(28))
    k, v = layers(), layers()
    buffers = KVBuffers(k=k, v=v, k_data_ptrs=torch.tensor([x.data_ptr() for x in k]),
                        v_data_ptrs=torch.tensor([x.data_ptr() for x in v]), layout=KVBufferLayout.NHD)
    info = MHABufferInfo(buffers=buffers, page_size=64, head_num=2, head_dim=128,
                         v_head_dim=128, dtype=k[0].dtype, device=device.device)
    pool = MHATokenToKVPoolHost(info, 2, 0, 64, "page_first_direct", pin_memory=False,
                               device_capacity_tokens=256, start_layer=0, end_layer=28,
                               host_token_capacity=cap * 64)
    group = HostPoolGroup([PoolEntry(PoolName.KV, pool, device, lambda i: i, True)])
    config = HiCacheStorageConfig(0, 1, 0, 1, 0, 1, False, False, True, "kv")
    store = HiCacheFile(config, file_path=str(directory))
    require(Path(store.file_path) == Path(directory), "unexpected file directory")
    cache.cache_controller = Obj(mem_pool_host=group, storage_host_pool=group, storage_backend=store)
    cache.host_pool_group = group
    cache.components[0]._full_kv_pool_host = pool
    cache.tree_core.set_hicache_enabled()
    cache.enable_storage = True
    return Physical(Obj(tree_cache=cache, kv_control_service=None), sessions), pool, store


def seed(b, pool, store):
    import torch
    ids = {}
    data = pool.get_dummy_flat_data_page()
    require(data.nbytes == 1835008, "unexpected page size")
    for hashes in b.hashes.values():
        for h in hashes:
            ids[h] = len(ids) + 1
            data.view(torch.int16).fill_(ids[h])
            require(store.set(h, data), "write failure")
    require(b.durable() and len(ids) == b.total, "incomplete backing files")
    return ids


def compare(b, pool, ids, key):
    import torch
    count = 0
    for start, end, node in b.path(key):
        for offset, index in enumerate(node.component_data[0].host_value[::64]):
            data = pool.get_data_page(int(index)).view(torch.int16)
            expected = ids[b.hashes[key][start + offset]]
            require(bool(torch.all(data == expected)), "wrong page contents")
            count += 1
    require(count == len(b.hashes[key]), "short prefix")
    return count


def transfer(b, key, start, n):
    ticket = Read(1, key, start, n, False, 0, 0)
    slots = b.reserve(ticket)
    require(slots is not None, "failed allocation")
    b.start(ticket, slots, 0)
    require(b.finish(ticket, True), "insert failed")


def drain(b):
    for key in b.keys:
        b.evict("host", key, len(b.hashes[key]))
    require(b.pool.available_size() == b.pool.size, "host slot leak")


def check(group, name, b, pool, ids, path, kernel):
    rows = requests(group)
    hot = engine.simulator.warm([r.pages for r in rows], group["host"])
    for r, count in zip(rows, hot):
        if count:
            transfer(b, r.key, 0, count)
    log = Recorder(path)
    try:
        s = Scheduler(rows, b, policy(name, kernel), log, group["page_us"], group["batch"])
        now = checked = restored = 0
        for _ in range(100 * len(rows)):
            s.tick(now)
            if all(r.phase == "idle" for r in s.rows.values()):
                s.complete()
                break
            if s.queue.ticket:
                # Wait for actual worker completion before advancing the test clock.
                b.pending[1].result(timeout=30)
                restored += s.queue.ticket.count
                now += s.queue.ticket.count * s.page_us
            changed = False
            for r in tuple(s.rows.values()):
                if r.phase == "waiting" and r.key in s.ready:
                    checked += compare(b, pool, ids, r.key)
                    s.admit(r.key, s.now)
                    s.release(r.key, s.now)
                    s.released(r.key, s.now)
                    changed = True
            if not s.queue.ticket and not changed:
                future = [r.due for r in s.rows.values() if r.phase == "waiting" and r.due > now]
                if s.gate and s.gate > now:
                    future.append(s.gate)
                require(future, "host check stalled")
                now = min(future)
        else:
            raise RuntimeError("host check did not terminate")
        require(checked == b.total, "unverified pages")
    finally:
        log.close()
    drain(b)
    return dict(policy=name, size=len(rows), verified_pages=checked, issued_pages=restored,
                available_pages=b.pool.available_size() // 64, decisions=parity(events(path), policy(name)),
                sha256=engine.sha(path), log=path.name)


def main():
    import torch
    import sglang
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", type=int, choices=SIZES, nargs="+", default=list(SIZES))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--storage", type=Path, required=True)
    args = p.parse_args()
    check_inputs()
    args.output.mkdir(exist_ok=True, parents=True)
    info = dict(runtime=verify(Path(sglang.__file__).resolve().parents[2]), pack="test1",
                page_bytes=1835008, torch=str(torch.__version__), sources=source_hashes(True),
                environment=environment(), results=[])
    with tempfile.TemporaryDirectory() as tmp:
        kernel = Path(tmp) / "order.so"
        info["rust"] = compile_kernel(kernel)
        for size in args.sizes:
            group = wave("test1", size)
            with tempfile.TemporaryDirectory(dir=args.storage) as folder:
                b, pool, store = fixture(group["host"], folder, group["sessions"])
                try:
                    ids = seed(b, pool, store)
                    for name in ("Ours", "MDD", "Native", "TripleKV", "CacheWise"):
                        result = check(group, name, b, pool, ids, args.output / f"{size}-{name}.jsonl.gz", kernel)
                        info["results"].append(result)
                        print(result, flush=True)
                        write(args.output / "host.json", info)
                finally:
                    b.close()
                    store.close()
                del b, pool, store
                gc.collect()


if __name__ == "__main__":
    main()
