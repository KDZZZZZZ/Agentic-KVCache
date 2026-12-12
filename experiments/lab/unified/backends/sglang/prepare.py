"""Stage exactly one SGLang adapter. Never patch the source directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from unified.protocols.baseline import LOCK, check_inputs, engine, runtime_hash

PATCH = Path(__file__).with_name("runtime.patch")


def stamp(root):
    return dict(runtime=runtime_hash(root), patch=engine.sha(PATCH), base=LOCK["sglang"])


def verify(root):
    data = json.loads((root / "unified-runtime.json").read_text())
    if data != stamp(root):
        raise ValueError("stale or changed runtime")
    return data


def prepare(source, dest):
    check_inputs()
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "stage"
        root.mkdir()
        if source.is_dir():
            shutil.copytree(source / "python", root / "python", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            with tarfile.open(source) as archive:
                for m in archive:
                    parts = Path(m.name).parts
                    if m.isfile() and len(parts) > 2 and parts[1] == "python":
                        m.name = str(Path(*parts[1:]))
                        archive.extract(m, root, filter="data")
        if runtime_hash(root) != LOCK["python_tree_sha256"]:
            raise ValueError("expected pristine pinned SGLang python tree")
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(root.parent.resolve()))
        for args in (["--check"], []):
            subprocess.run(["git", "apply", *args, str(PATCH)], cwd=root, env=env, check=True)
        for line in PATCH.read_text().splitlines():
            if line.startswith("+++ b/"):
                path = root / line[6:]
                code = path.read_text()
                if "unified_kv" not in code:
                    raise RuntimeError("adapter skipped")
                compile(code, str(path), "exec")
        (root / "unified-runtime.json").write_text(json.dumps(stamp(root)))
        root.rename(dest)
    return verify(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    print(prepare(**vars(p.parse_args())))
