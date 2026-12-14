"""Replay only the selector on frozen Ours states, with no counterfactual time claim."""

import csv
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZipFile

from dispatch_rules import Dispatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab"))
from p3_v1.baseline import Baseline  # noqa: E402
from unified.core.events import events  # noqa: E402
from unified.core.state import Snapshot  # noqa: E402


def inspect(stream, stage, size, *, actual=None, verify_order=None):
    hints = set()
    mdd = Dispatch("mdd")
    expected = actual or ("base" if stage == "a" else "plan")
    issued = pages = offers = disagreed = changed = 0
    offers_left: list[str] = []
    for e in stream:
        if e["kind"] == "decision":
            offers_left = []
            s = Snapshot.decode(e["snapshot"])
            plan = e["plan"]
            pending = {r.key: r for r in s.pending}
        if e["kind"] not in ("issue", "defer"):
            continue
        now = e["at"]
        if e["version"] != s.version:
            raise ValueError("stale plan")
        if not offers_left:
            offers_left = [
                k
                for k in plan["read_order"]
                if not pending[k].ready
                and (
                    pending[k].due <= now
                    or (
                        k in plan["prefetch"]
                        and (k, pending[k].turn) not in hints
                        and s.now + plan["delays"][k] <= now
                    )
                )
            ]

        def pick(rule):
            return next(
                rule.offers(
                    offers_left,
                    lambda k: pending[k].due <= now,
                    lambda k: pending[k].due - now,
                    lambda k: pending[k].pages - pending[k].host,
                    s.page_us,
                )
            )

        key = e["key"]
        if pick(Dispatch(expected)) != key:
            raise ValueError(("cannot reproduce actual offer", s.version, key))
        if (
            verify_order is not None
            and verify_order(offers_left, pending, now, s.page_us, expected)[0] != key
        ):
            raise ValueError(("independent dispatch mismatch", s.version, key))
        alt = pick(mdd)
        offers += 1
        disagreed += key != alt
        if e["kind"] == "defer":
            offers_left.remove(key)
        else:
            issued += 1
            changed += key != alt
            pages += e["count"]
            if not e["demand"] and e["start"] + e["count"] == pending[key].pages:
                hints.add((key, pending[key].turn))
            offers_left = []
    return dict(
        stage=stage,
        n=size,
        actual=expected,
        offers=offers,
        issues=issued,
        pages=pages,
        conflicts=mdd.counts["conflicts"],
        inversions=mdd.counts["inversions"],
        mdd_vs_actual=disagreed,
        mdd_vs_issued=changed,
    )


def rows():
    base = Baseline()
    with ZipFile(base.home / "evidence.zip") as z:
        for stage in ("a", "b"):
            for n in base.lock["sizes"]:
                r = base.rows[stage, n, "Ours"]
                if stage == "a":
                    path = "shared-host/" + r["log"]
                    check = r["sha256"]
                else:
                    path = f"shared-six/{r['run']}/{r['attempt']}/events.jsonl.gz"
                    check = r["raw"]["events.jsonl.gz"]
                if sha256(z.read(path)).hexdigest() != check:
                    raise ValueError("changed event log")
                with z.open(path) as raw:
                    row = inspect(events(raw), stage, n)
                if row["pages"] != int(r["read_pages"]):
                    raise ValueError("missing reads")
                print(row)
                yield row


if __name__ == "__main__":
    result = list(rows())
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    with (dest / "frozen_offers.csv").open("w", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, list(result[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(result)
