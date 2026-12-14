"""Deduplicated duration errors on all test sessions, including the unused suffixes."""

import forecast
from replay import HERE, bench, e, matrix, overview


def results():
    import hold_forecast

    rows = []
    seen = set()
    for data in overview.formal.DATA:
        path = overview.formal.HOLD / f"{data}.json.gz"
        info = matrix.read(overview.formal.HOLD / f"{data}.manifest.json")
        sha = info["file_sha256"]
        model, count = forecast.model_for(path, sha)
        doc, packs = e.dataset(path, sha)
        raw = doc.get("sets", doc.get("packs"))
        for name in ("test1", "test2", "test3"):
            seq = packs[name]
            for s in raw[name]:
                sid = (data, s["session_id"])
                if sid in seen:
                    raise ValueError("Duplicate evaluation session")
                seen.add(sid)
            if not all(len(s) == 6 for s in seq):
                raise ValueError("Not a six-turn test")
            rows.append(dict(dataset=info["dataset"], pack=name, sha256=sha, train_sessions=count,
                             eval_sessions=len(seq), **hold_forecast.errors(seq, model.apply(seq))))
    if len(seen) != 4021 or sum(r["observations"] for r in rows) != 24126:
        raise ValueError("Incomplete holdout")
    return rows


if __name__ == "__main__":
    rows = results()
    folder = HERE / "results" / ("mae-" + e.digest([forecast.sources(), rows])[:12])
    folder.mkdir(parents=True, exist_ok=True)
    bench.write_csv(folder / "test.csv", rows)
    matrix.dump(folder / "manifest.json", dict(scope="mae", sources=forecast.sources(),
                                             files={"test.csv": e.sha(folder / "test.csv")}))
    print(folder)
    for d in (*overview.SOURCES, "ALL"):
        sample = [r for r in rows if d == "ALL" or r["dataset"] == d]
        print(d, sum(r["eval_sessions"] for r in sample),
              *[round(sum(r[k]*r["observations"] for r in sample)/sum(r["observations"] for r in sample))
                for k in ("baseline_mae_us", "forecast_mae_us")])
