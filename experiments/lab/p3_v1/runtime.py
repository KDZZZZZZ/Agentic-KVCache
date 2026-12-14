"""Load the archived executor in an isolated process; never import the live lab."""
from hashlib import file_digest
import os
from pathlib import Path
import sys
from zipfile import ZipFile

from .baseline import HERE


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def unpack(baseline, stage, root):
    if stage not in ("a", "b"):
        raise ValueError("expected P3a or P3b")
    target = root / stage
    with ZipFile(baseline.release) as z:
        for member in z.namelist():
            if member.startswith(stage + "/"):
                z.extract(member, root)
    lab = target / "experiments/lab"
    rules = lab / "unified/executor/reclamation.py"
    # Keep the original implementation byte for byte. The only additional
    # module maps the P1 plugin interface to a role the frozen executor knows.
    rules.rename(rules.with_name("v1_rules.py"))
    rules.write_bytes((HERE / "binding.py").read_bytes())
    return lab


def activate(baseline, stage, root):
    if "unified" in sys.modules or "engine" in sys.modules:
        raise RuntimeError("start the v1 runner in a fresh process")
    lab = unpack(baseline, stage, root)
    sys.path.insert(0, str(lab))
    from unified.protocols.baseline import LAB, check_inputs, source_hashes
    check_inputs()
    expected = dict((baseline.host if stage == "a" else baseline.gpu)["sources"])
    entry = "experiments/lab/unified/executor/"
    expected[entry + "v1_rules.py"] = expected[entry + "reclamation.py"]
    expected[entry + "reclamation.py"] = sha(HERE / "binding.py")
    if LAB != lab.resolve() or source_hashes(True) != expected:
        raise ValueError("executor differs from P3-v1")


def _order_adapter(plugin):
    if plugin in ("Dynasearch-1T-Ours", "Dynasearch-3T-Ours"):
        return HERE / "warm_ours_order.py"
    if plugin in ("Dynasearch-1T", "Dynasearch-1T-H", "Dynasearch-1T-H-First", "Dynasearch-3T", "FBSC"):
        return HERE / "warm_order.py"
    return None


def candidate(name):
    """Resolve a local planner or snapshot plugin and every declared dependency."""
    from unified.protocols.baseline import engine
    lab = HERE.parent
    if name in engine.methods.NAMES and name not in engine.methods.catalog.BASES:
        return name, dict(plugin=name, interface="builtin", files=engine.sources(name))
    kind, sep, filename = name.partition(":")
    if sep and kind in ("p1", "snapshot"):
        path = Path(filename).resolve(strict=True)
    else:
        if Path(name).name != name:
            raise ValueError("use p1:PATH or snapshot:PATH for a plugin file")
        choices = [base / (name + ".py") for base in (lab / "planners", lab.parent / "time-domain/certified")]
        matches = [p for p in choices if p.is_file()]
        if len(matches) != 1:
            raise ValueError("expected one registered planner, or use p1:PATH / snapshot:PATH")
        path, kind = matches[0].resolve(), "p1"
    spec = f"{kind}:{path}"
    # engine.sources also includes locked helpers, whose identity is already
    # covered by release.zip. External paths here are normalized for Windows/WSL.
    deps = {}
    for filename, digest in engine.sources(spec, path).items():
        dep = Path(filename)
        if dep.is_absolute():
            deps[Path(os.path.relpath(dep, path.parent)).as_posix()] = digest
    if path.name not in deps:
        raise ValueError("missing plugin identity")
    source = dict(plugin=path.stem, interface=kind, files=deps)
    adapter = _order_adapter(path.stem)
    if kind == "p1" and path.parent == lab / "planners" and adapter is not None:
        source["prepare"] = sha(adapter)
    return spec, source


def execution_name(name, source):
    if "prepare" not in source:
        return name
    # The SGLang scheduler runs in a separate Python process. Both processes
    # import the same plugin and compile the same kernel outside measured time.
    os.environ["P3_V1_ORDER_PLUGIN"] = name.split(":", 1)[1]
    return "p1:" + str(_order_adapter(source["plugin"]))
