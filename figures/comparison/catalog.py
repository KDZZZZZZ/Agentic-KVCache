"""Canonical order for all comparable policies in the 122-condition CPU suite."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PLOTS = HERE / "plots"
SOURCES = ("LMCache", "FreeInference", "TraceLab")
BASES = (
    "MDD-Base",
    "A",
    "TripleKV-Oracle",
    "Nalar",
    "CacheWise",
    "RR-Evict",
    "TokenCake",
    "Continuum",
    "MIA-style",
)
CONTROL = ("MDD-Exact", "EDD-Exact", "E")
ORIGINAL = ("Marginal", "Ours", "Old-2", "Fusion", "Time-Linear", "Time-Full", "Linear-2", "Full-2")
RETURN = ("Return-2", "Return-Guide", "Return-Roll")
REFINE = ("Head-W3", "Full-W3", "Return-W3", "Beam-2", "HotBeam-2", "HotBeam-W3")
PROBES = ("Ours + Head", "Return-2 / Linear", "Head-W3 / Linear", "Ours + JIT0", "Return-Guide + JIT0")
OURS = ORIGINAL + RETURN + REFINE
CANDIDATES = OURS + PROBES
ALL = BASES + CONTROL + CANDIDATES
GROUPS = ("外部基线", "机制与归档对照", "已有版本", "探索组合")
GROUP = {m: group for group, methods in zip(GROUPS, (BASES, CONTROL, OURS, PROBES)) for m in methods}
LABEL = {m: {"A": "LRU (A)", "E": "E (archive)"}.get(m, m) for m in ALL}
