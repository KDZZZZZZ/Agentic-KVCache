"""P1 pending-set projection on the v4 real engine, isolated from the dynamic-MDD control."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from p3b_scale.demand import install, resident, rust_runtime, window  # noqa: E402

base_build = rust_runtime.build
OWNER = install.HOOK.with_name("p3b_global_owner.py")
PLAN = install.HOOK.with_name("p3b_global_plan.py")
LIFETIME = install.HOOK.with_name("p3b_joint.py")


def build():
    base, _ = base_build()
    manifest = json.loads((base / install.META).read_text())
    sources = {OWNER: HERE / "global_owner.py", PLAN: HERE / "global_plan.py"}
    inputs = {str(path): install.digest(src) for path, src in sources.items()}
    inputs.update(driver=install.digest(Path(__file__)), parent=install.digest(base / install.META))
    key = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]
    dest = base.with_name("agentic-kv-p3b-global-" + key)
    if not dest.exists():
        with TemporaryDirectory(dir=base.parent, prefix="p3b-global-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(base, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for rel, source in sources.items():
                shutil.copyfile(source, root / rel)
            hook = root / install.HOOK
            install.replace(hook, "    cache._p3b_demand = state", """    state.in_service = set()
    cache._p3b_demand = state""")
            install.replace(hook, 'event("p3b_dispatch_ready", policy=state.policy,',
                            'event("p3b_dispatch_ready", policy=state.policy, global_mode=True,')
            install.replace(hook, "        operations.sort(key=speculative)", """        if self.policy in ("Ours", "MDD-Base"):
            from sglang.srt.mem_cache.p3b_global_owner import order
            return order(self, cache, operations, speculative)
        operations.sort(key=speculative)""")
            install.replace(hook, "        ids = demand_ids(op)", """        ids = demand_ids(op)
        if ids:
            self.in_service.add(sid(op))""")
            install.replace(root / LIFETIME, "    carried = len(keep)", """    from sglang.srt.mem_cache.p3b_global_owner import remember
    remember(state, mapping)
    carried = len(keep)""")
            data = dict(manifest, aligned=dict(inputs=inputs, hook=install.digest(hook),
                                              lifetime=install.digest(root / LIFETIME)))
            (root / install.META).write_text(json.dumps(data, indent=2) + "\n")
            root.rename(dest)
    saved = json.loads((dest / install.META).read_text())
    own = saved.pop("aligned")
    if (saved != manifest or own["inputs"] != inputs or own["hook"] != install.digest(dest / install.HOOK)
            or own["lifetime"] != install.digest(dest / LIFETIME)
            or any(inputs[str(rel)] != install.digest(dest / rel) for rel in sources)
            or install.digest(dest / rust_runtime.LIB) != manifest["rust"]["library"]):
        raise ValueError("Global runtime drift")
    for source in (base / "python").rglob("*.py"):
        path = source.relative_to(base)
        if path not in (LIFETIME, install.HOOK) and install.digest(source) != install.digest(dest / path):
            raise ValueError(f"Global source drift at {path}")
    return dest, rust_runtime.rust_planner.load(dest / rust_runtime.LIB)


def first_hint(controller, plan, seen, jobs, now, at):
    """P1 may issue a late prefetch. Do not skip it or queue its successors."""
    if not hasattr(controller, "opening_rank"):
        controller.opening_rank = {seen[j][0].sid: k for k, j in enumerate(plan.order)}
    order = plan.order
    if controller.name == "MDD-Base":
        ranks = controller.opening_rank
        order = sorted(range(len(jobs)), key=lambda j: ranks.get(seen[j][0].sid, len(ranks)))
    for j in order:
        w, device, _ = seen[j]
        n, hot, _, _ = jobs[j]
        if (controller.pending.get(w.sid) is not w or w.due <= at or hot == n
                or now + plan.delay[j] > at or w.retry_at > at):
            continue
        count = min(n - hot, controller.batch or n)
        end = (device + hot + count) * controller.e.page
        if w.attempted == (end, device, hot) and w.tries >= 3:
            continue
        return [(j, end, count)], [], at + count * controller.delta > w.due
    return [], [], False


def main():
    if "--rust" not in sys.argv:
        sys.argv.insert(1, "--rust")
    with patch.object(rust_runtime, "build", build), patch.object(window, "choose", first_hint):
        resident.main()


if __name__ == "__main__":
    main()
