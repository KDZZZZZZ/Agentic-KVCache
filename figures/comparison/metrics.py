"""Recreate all plotted numbers from paired condition-level rows."""

import csv
from collections import Counter, defaultdict
from functools import lru_cache

from catalog import ALL, BASES, CANDIDATES, DATA, GROUP, SOURCES

BEST = "best_external_per_cell"
MDD = "MDD-Base"


def read(name):
    with (DATA / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (DATA / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def counts(differences):
    v = list(differences)
    return sum(d < 0 for d in v), v.count(0), sum(d > 0 for d in v)


class Results:
    def __init__(self):
        self.data = {name: {} for name in ALL}
        self.meta = {}
        for r in read("cells.csv"):
            k = (r["dataset"], r["cell"])
            m = r["method"]
            signature = (
                r["pack"],
                int(r["concurrency"]),
                float(r["capacity_multiple"]),
                float(r["speed_multiple"]),
                int(r["capacity_pages"]),
                int(r["page_us"]),
                int(r["recoveries"]),
            )
            if k in self.data[m] or self.meta.setdefault(k, signature) != signature:
                raise ValueError((m, k))
            self.data[m][k] = r
        self.keys = sorted(
            self.meta,
            key=lambda k: (
                SOURCES.index(k[0]),
                self.meta[k][0],
                self.meta[k][2],
                self.meta[k][1],
                self.meta[k][3],
            ),
        )
        self.by_source = {s: [k for k in self.keys if k[0] == s] for s in SOURCES}
        if [len(v) for v in self.by_source.values()] != [34, 44, 44] or any(
            set(v) != set(self.keys) for v in self.data.values()
        ):
            raise ValueError("Incomplete condition alignment")
        self.j = {m: {k: int(row["J_us"]) for k, row in self.data[m].items()} for m in ALL}
        self.j[BEST] = {k: min(self.j[b][k] for b in BASES) for k in self.keys}
        # A zero is excluded only if all methods attain zero in the same condition.
        self.active = [k for k in self.keys if any(self.j[m][k] != 0 for m in ALL)]
        self.zero = len(self.keys) - len(self.active)
        if self.zero != 92 or any(self.j[BEST][k] <= 0 for k in self.active):
            raise ValueError("Shared zero-wait count changed. Review captions and scales.")
        self.total = {
            m: {s: sum(self.j[m][k] for k in self.by_source[s]) / 1e6 for s in SOURCES} for m in self.j
        }
        self.gain = {
            m: {s: 100 * (1 - self.total[m][s] / self.total[MDD][s]) for s in SOURCES} for m in ALL
        }
        self.plan = {
            m: sum(float(r["plan_cpu_ms"]) for r in rows.values())
            / sum(int(r["replans"]) for r in rows.values())
            for m, rows in self.data.items()
        }

    def pair(self, m, b, metric="J_us"):
        if metric == "J_us":
            return counts(self.j[m][k] - self.j[b][k] for k in self.active)
        return counts(int(self.data[m][k][metric]) - int(self.data[b][k][metric]) for k in self.active)

    def output(self):
        summary = []
        for m in ALL:
            for s in SOURCES:
                keys = self.by_source[s]
                sub = [k for k in keys if k in self.active]
                win, tie, loss = counts(self.j[m][k] - self.j[BEST][k] for k in sub)
                summary.append(
                    dict(
                        method=m,
                        group=GROUP[m],
                        source=s,
                        n=len(keys),
                        active=len(sub),
                        sum_J_s=self.total[m][s],
                        reduction_vs_MDD_pct=round(self.gain[m][s], 6),
                        wins_vs_best=win,
                        ties_vs_best=tie,
                        losses_vs_best=loss,
                        plan_ms_per_call_all_sources=round(self.plan[m], 7),
                    )
                )
        write("overview.csv", summary)
        pairs = []
        for m in ALL:
            for b in (*BASES, "MDD-Exact", BEST):
                for metric in ("J_us", "p99_us"):
                    if b == BEST and metric != "J_us":
                        continue
                    wins, ties, losses = self.pair(m, b, metric)
                    pairs.append(
                        dict(
                            method=m,
                            other=b,
                            field=metric,
                            win=wins,
                            tie=ties,
                            loss=losses,
                            shared_zero_excluded=self.zero,
                        )
                    )
        write("pairs.csv", pairs)
        write(
            "conditions.csv",
            [
                dict(
                    source=k[0],
                    cell=k[1],
                    best_external_J_us=self.j[BEST][k],
                    best_external=" | ".join(b for b in BASES if self.j[b][k] == self.j[BEST][k]),
                    **{m: self.j[m][k] for m in CANDIDATES},
                )
                for k in self.active
            ],
        )


@lru_cache(maxsize=1)
def results():
    return Results()


def snapshot_stats():
    by_method = defaultdict(list)
    opt = {}
    for row in read("snapshots.csv"):
        key = row["case"]
        v = int(row["OPT"])
        if opt.setdefault(key, v) != v or int(row["ordered_J"]) < v:
            raise ValueError(key)
        by_method[row["method"]].append((key, int(row["ordered_J"]) - v))
    if len(opt) != 900 or len(by_method) != 23:
        raise ValueError("Unexpected snapshot population")
    ans = {}
    for name, rows in by_method.items():
        if Counter(k for k, g in rows) != Counter(opt.keys()):
            raise ValueError(name)
        ans[name] = dict(
            method=name,
            hits=sum(g == 0 for _, g in rows),
            n=len(opt),
            total_J=sum(opt.values()) + sum(g for _, g in rows),
            gap=sum(g for _, g in rows),
        )
    return ans


if __name__ == "__main__":
    obj = results()
    obj.output()
    write("exact.csv", list(snapshot_stats().values()))
    print(len(obj.keys), "paired cells,", len(obj.active), "active", len(ALL), "methods")
