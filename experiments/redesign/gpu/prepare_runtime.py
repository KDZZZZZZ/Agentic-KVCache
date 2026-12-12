"""Materialize the pinned, instrumented SGLang Python sources outside the working copy."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "experiments/kv-replay/kv_experiments"


HOOKS = (
    ("managers/scheduler.py", '        """Run a batch."""',
     '        from sglang.srt.mem_cache import p3b_l2_observer\n        p3b_l2_observer.check_rows(batch)'),
    ("mem_cache/allocation.py", '        event("request_kv_bound", rid=req.rid)',
     '        from sglang.srt.mem_cache import p3b_l2_observer\n        p3b_l2_observer.bind(batch.tree_cache, req)'),
    ("managers/scheduler_components/batch_result_processor.py", '                        req.output_ids.append(next_token_id)',
     '                        if len(req.output_ids) == 1:\n                            from sglang.srt.mem_cache import p3b_l2_observer\n                            p3b_l2_observer.first_token(self.tree_cache, req)'),
    ("mem_cache/unified_radix_cache.py", '        """Called per scheduler step to poll async HiCache events."""',
     '        from sglang.srt.mem_cache import p3b_l2_observer\n        p3b_l2_observer.poll(self)'),
    ("mem_cache/common.py", '    event("request_kv_released", rid=req.rid, checkpoint=bool(checkpoint))',
     '    from sglang.srt.mem_cache import p3b_l2_observer\n    p3b_l2_observer.release(tree_cache, req, checkpoint)'),
)


def prepare(repo, target, observe_host=False, wsl_reserve=False):
    provenance = json.loads((ARCHIVE / "PROVENANCE.json").read_text())
    revision = provenance["code_sources"]["engine"]["revision"]
    patch = ARCHIVE / "gpu/engine.patch"
    expected = {"revision": revision, "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest()}
    observer = Path(__file__).with_name("l2_observer.py")
    if observe_host:
        expected.update(host_observer_sha256=hashlib.sha256(observer.read_bytes()).hexdigest(),
                        observation_hooks_sha256=hashlib.sha256(json.dumps(HOOKS).encode()).hexdigest())
    if wsl_reserve:
        expected.update(host_memory_reserve_gib=8, upstream_host_memory_reserve_gib=10)
    stamp = target / "p3b-source.json"
    if stamp.exists() and json.loads(stamp.read_text()) == expected:
        return
    target.mkdir(exist_ok=True, parents=True)
    if any(target.iterdir()):
        raise ValueError(f"Use an empty destination for the pinned source: {target}")
    git = ["git", "-c", f"safe.directory={repo}", "-C", str(repo)]
    with subprocess.Popen([*git, "archive", revision, "python"], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as files:
            files.extractall(target, filter="data")
        if proc.wait():
            raise RuntimeError("git archive failed")
    subprocess.run(["git", "apply", "--ignore-space-change", str(patch)], cwd=target, check=True)
    if wsl_reserve:
        # The 15.2 GiB WSL guest otherwise rejects the 1,432-page pool before
        # timing begins. Retain the availability check and explicit pool sizes.
        base = target / "python/sglang/srt/mem_cache/pool_host/base.py"
        content = base.read_text()
        anchor = "HICACHE_HOST_MEMORY_RESERVE_BYTES: int = 10 * (1024**3)"
        if content.count(anchor) != 1:
            raise ValueError("Unexpected host memory reserve in pinned source")
        base.write_text(content.replace(anchor, anchor.replace("= 10", "= 8")))
    if observe_host:
        srt = target / "python/sglang/srt"
        copyfile(observer, srt / "mem_cache/p3b_l2_observer.py")
        for relative, anchor, extra in HOOKS:
            path = srt / relative
            content = path.read_text()
            if content.count(anchor) != 1:
                raise ValueError(f"Native L2 observation hook did not match {relative}")
            path.write_text(content.replace(anchor, anchor + "\n" + extra))
    stamp.write_text(json.dumps(expected, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--observe-host", action="store_true")
    parser.add_argument("--wsl-reserve", action="store_true",
                        help="Reserve 8 GiB for the OS in this local WSL runtime")
    opts = parser.parse_args()
    prepare(opts.checkout.resolve(), opts.target.resolve(), opts.observe_host, opts.wsl_reserve)
