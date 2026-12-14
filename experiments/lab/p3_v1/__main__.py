"""Verify P3-v1 or compare one policy without rescheduling the controls."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from .baseline import Baseline, HERE
from .runner import execute_candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="check the sealed code and reports")
    verify.add_argument("--raw", action="store_true", help="also verify the local raw backup")
    for action in ("plan", "run", "compare"):
        p = commands.add_parser(action)
        p.add_argument("policy", help="registered planner, p1:FILE, snapshot:FILE or frozen control")
        p.add_argument("--stage", choices=["a", "b", "both"], default="both")
        p.add_argument("--sizes", type=int, choices=[64, 128, 256], nargs="+", default=[64, 128, 256])
        if action == "run":
            for option in ("model", "runtime", "storage"):
                p.add_argument("--" + option, default=os.environ.get(option.upper()))
    args = parser.parse_args()
    base = Baseline()
    if args.command == "verify":
        print(f"P3-v1: {len(base.rows)} controls, {sum(r['n'] for r in base.rows.values())} recoveries")
        if args.raw:
            print(f"{base.verify_raw()} archived files verified")
        return
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("duplicate size")
    name = {"MDD-Base": "MDD", "A": "Native", "TripleKV-Oracle": "TripleKV"}.get(args.policy, args.policy)
    if name in base.lock["policies"]:
        for stage in (("a", "b") if args.stage == "both" else (args.stage,)):
            for size in args.sizes:
                rows = base.compare(stage, size, base.rows[stage, size, name])
                print(f"{stage} {size} {name} frozen {rows[0]['metric']}={rows[0]['candidate_us']}",
                      *(f"{r['baseline']}={r['gain_pct']:+.4f}%" for r in rows))
        return
    if args.stage == "both":
        # Each half has its own archived Python tree and module cache.
        for stage in ("a", "b"):
            subprocess.run([sys.executable, "-B", "-m", "p3_v1", *sys.argv[1:], "--stage", stage], check=True)
        return
    if args.command == "run" and args.runtime:
        sys.path.insert(0, str(Path(args.runtime).resolve() / "python"))
    execute_candidate(base, args, args.stage, HERE.parent / "unified/runs/v1-candidates")


if __name__ == "__main__":
    main()
