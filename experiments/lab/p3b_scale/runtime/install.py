"""Build an immutable WSL copy of the pinned runtime with one additional command."""
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

BASE = Path("/var/tmp/agentic-kv-p3b-runtime-762106e-rows-v2-reserve8")
DEST = BASE.with_name("agentic-kv-p3b-runtime-762106e-batch-v4")
PACKAGE = Path("python/sglang/srt")
SERVICE = PACKAGE / "managers/kv_control/service.py"
ADAPTER = PACKAGE / "mem_cache/unified_cache/kv_control_adapter.py"
EXTENSION = SERVICE.with_name("p3b_batch.py")
META = "p3b-source.json"
PINNED = {
    SERVICE: "a60ed5c5cca9c7fab1b018a47f994f7dee1f17fd0df9e5b030e8cc61d1162fb3",
    ADAPTER: "6642046d915a0a9df08f9e88beaeedb62f2cd81cbcaeb70de18767cecf410dde",
}


def sha(body):
    return hashlib.sha256(body).hexdigest()


def patch(source):
    text = source.decode()
    for old, new in (
        ("from sglang.srt.managers.kv_control.controller import KVControl",
         "from sglang.srt.managers.kv_control.controller import KVControl\n"
         "from sglang.srt.managers.kv_control.p3b_batch import ResidencyBatch, batch_residency"),
        ("| Residency | Capacity", "| Residency | ResidencyBatch | Capacity"),
        ("        if isinstance(command, Residency):",
         "        if isinstance(command, ResidencyBatch):\n"
         "            return batch_residency(self, command)\n"
         "        if isinstance(command, Residency):"),
    ):
        if text.count(old) != 1:
            raise ValueError("Unexpected scheduler service")
        text = text.replace(old, new)
    return text.encode()


def build(base=BASE, dest=DEST):
    for path, signature in PINNED.items():
        if sha((base / path).read_bytes()) != signature:
            raise ValueError(f"Unrecognized pinned source: {path}")
    source = patch((base / SERVICE).read_bytes())
    extension = Path(__file__).with_name("p3b_batch.py").read_bytes()
    manifest = json.loads((base / META).read_bytes())
    manifest["batch_residency"] = dict(
        version="batch-v4", base_service_sha256=PINNED[SERVICE], adapter_sha256=PINNED[ADAPTER],
        service_sha256=sha(source), extension_sha256=sha(extension), installer_sha256=sha(Path(__file__).read_bytes()),
    )
    if dest.exists():
        if (json.loads((dest / META).read_bytes()) != manifest or (dest / SERVICE).read_bytes() != source
                or (dest / EXTENSION).read_bytes() != extension or sha((dest / ADAPTER).read_bytes()) != PINNED[ADAPTER]):
            raise ValueError(f"Different runtime exists at {dest}")
        return dest
    with TemporaryDirectory(dir=dest.parent, prefix="p3b-batch-") as stage:
        target = Path(stage) / "runtime"
        shutil.copytree(base, target, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (target / SERVICE).write_bytes(source)
        (target / EXTENSION).write_bytes(extension)
        (target / META).write_text(json.dumps(manifest, indent=2) + "\n")
        target.rename(dest)
    return dest


if __name__ == "__main__":
    print(build())
