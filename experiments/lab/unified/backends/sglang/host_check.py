"""Exercise real HiCache file, host pool, radix tree and read worker without CUDA.
Six suspensions per session, calibrated logical time, and real host transfers.
"""
import argparse
import gc
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as Obj
from unified.audit.host import audit
from unified.audit.metrics import require
from unified.audit.parity import parity
from unified.core.events import Recorder, events
from unified.core.state import Read
from unified.executor.reclamation import protocol
from unified.policies.fast import compile_kernel
from unified.policies.registry import P1, policy
from unified.protocols.baseline import HERE, check_inputs, engine, environment, source_hashes
from unified.protocols.copilot import SIZES
from unified.protocols.trial import workload, write
from .host_io import HostPhysical
from .host_replay import replay_chain
from .physical import Physical
from .prepare import verify


def fixture(cap, directory, sessions, *, page_us=None):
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
    scheduler = Obj(tree_cache=cache, kv_control_service=None)
    backend = Physical(scheduler, sessions) if page_us is None else HostPhysical(scheduler, sessions, page_us)
    return backend, pool, store


def seed(b, pool, store):
    import torch
    ids: dict[str, int] = {}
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


def check(group, name, directory, path, kernel):
    rule = protocol(name, "lru")
    # The full input is private to the driver. Each prefix appears only at completion.
    empty = [dict(key=r["key"], sid=r["sid"], prefix=[]) for r in group["sessions"]]
    b, pool, store = fixture(group["host"], directory, empty, page_us=group["page_us"])
    try:
        require(b.host_free() == group["host"], "unexpected host capacity")
        log = Recorder(path)
        try:
            replay_chain(group, b, policy(name, kernel), log, rule, lambda k: compare(b, pool, b.ids, k))
        finally:
            log.close()
        require(b.pending is None and b.write_reserved == 0, "outstanding host allocation")
        require(store.batch_exists(list(b.ids)) == len(b.ids), "incomplete write-through")
        drain(b)
        available = b.host_free()
    finally:
        b.close()
        store.close()
    stats = audit(events(path), group, name, rule)
    return dict(policy=name, size=group["size"], effective_reclaim=rule.mode, respect_order=rule.respect_order,
                available_pages=available, decisions=parity(events(path), policy(name)), **stats,
                sha256=engine.sha(path), log=path.name)


def main():
    import torch
    import sglang
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", type=int, choices=SIZES, nargs="+", default=list(SIZES))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--profile", type=Path, default=HERE / "results/local_profile.json")
    args = p.parse_args()
    check_inputs()
    profile = json.loads(args.profile.read_text())
    require(all(type(profile.get(k)) is int and profile[k] > 0 for k in ("hold_us", "page_us")),
            "invalid host calibration")
    args.output.mkdir(exist_ok=True, parents=True)
    args.storage.mkdir(exist_ok=True, parents=True)
    info = dict(runtime=verify(Path(sglang.__file__).resolve().parents[2]), pack="test1", tier="tight",
                page_bytes=1835008, torch=str(torch.__version__), sources=source_hashes(True),
                environment=environment(), profile=engine.sha(args.profile), page_us=profile["page_us"],
                hold_us=profile["hold_us"], max_running=16, reclaim="lru", demand_first=True)
    manifest = args.output / "host.json"
    with tempfile.TemporaryDirectory() as tmp:
        kernel = Path(tmp) / "order.so"
        info["rust"] = compile_kernel(kernel)
        previous = json.loads(manifest.read_text()) if manifest.exists() else {}
        results = previous.pop("results", [])
        require(not previous or previous == info, "host run changed, use a new output directory")
        info["results"] = results
        for size in args.sizes:
            spec = dict(pack="test1", size=size, tier="tight", profile=profile, max_running=16, admission="ready")
            group = workload(spec)
            identity = engine.digest(group)
            group["hold_us"] = profile["hold_us"]
            for name in P1:
                path = args.output / f"{size}-{name}.jsonl.gz"
                saved = next((r for r in results if (r["size"], r["policy"]) == (size, name)), None)
                if saved is not None:
                    require(saved["input"] == identity and engine.sha(path) == saved["sha256"], "changed host run")
                    continue
                with tempfile.TemporaryDirectory(dir=args.storage) as folder:
                    result = check(group, name, folder, path, kernel)
                result["input"] = identity
                results.append(result)
                write(manifest, info)
                print(size, name, result["n"], result["ready_us"], result["verified_pages"], flush=True)
                gc.collect()


if __name__ == "__main__":
    main()
