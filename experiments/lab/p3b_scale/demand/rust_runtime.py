"""Compile the optional native planner once and pin it in a separate v4 runtime."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from p3b_scale.demand import install, joint, rust_planner

LIB = install.CPU / "libp3b_core.so"
BINDING = install.CPU / "rust_planner.py"


def build():
    base = joint.build()
    inputs = dict(parent=install.digest(base / install.META),
                  runtime=install.digest(Path(__file__)),
                  binding=install.digest(Path(rust_planner.__file__)),
                  source=install.digest(Path(__file__).with_name("rust_core.rs")),
                  compiler=subprocess.check_output(["rustc", "-vV"], text=True).strip())
    key = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]
    dst = base.with_name("agentic-kv-p3b-rust-" + key)
    manifest = json.loads((base / install.META).read_text())
    if not dst.exists():
        with TemporaryDirectory(dir=base.parent, prefix="p3b-rust-stage-") as work:
            root = Path(work) / "runtime"
            shutil.copytree(base, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copyfile(rust_planner.__file__, root / BINDING)
            library = rust_planner.build(root / install.CPU)
            digest = install.digest(library)
            # Preload on registration, well before the wave starts. A missing or
            # incompatible shared object fails registration, without fallback.
            hook = root / install.HOOK
            install.replace(hook, '    cache._p3b_demand = state', '''
    import rust_planner
    if Path(rust_planner.__file__).resolve().parent != root:
        raise RuntimeError("Unexpected Rust binding")
    state.decide = rust_planner.load(root / "libp3b_core.so")
    cache._p3b_demand = state''')
            install.replace(hook, 'event("p3b_dispatch_ready", policy=state.policy)',
                            f'event("p3b_dispatch_ready", policy=state.policy, rust_sha256="{digest}")')
            data = dict(manifest, rust=dict(inputs=inputs, library=digest, hook=install.digest(hook)))
            (root / install.META).write_text(json.dumps(data, indent=2) + "\n")
            root.rename(dst)
    meta = json.loads((dst / install.META).read_text())
    rust = meta.pop("rust")
    if (meta != manifest or rust["inputs"] != inputs or install.digest(dst / LIB) != rust["library"]
            or install.digest(dst / BINDING) != inputs["binding"] or install.digest(dst / install.HOOK) != rust["hook"]):
        raise ValueError("Rust runtime drift")
    for rel in (base / "python").rglob("*.py"):
        path = rel.relative_to(base)
        if path != install.HOOK and install.digest(rel) != install.digest(dst / path):
            raise ValueError(f"Runtime drift at {path}")
    return dst, rust_planner.load(dst / LIB)
