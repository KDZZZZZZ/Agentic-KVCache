"""Calibrate a separate duration predictor away from all evaluation sessions."""

import argparse
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import replay
from replay import e, matrix

VARIANTS = {"Forecast": replay.config(hold=False)}
TRAIN_START = 32


def sources():
    files = (Path(__file__).resolve(), e.methods.ARCHIVE / "hold_forecast.py")
    return replay.sources() | {e.relative(p): e.sha(p) for p in files}


@lru_cache(maxsize=8)
def model_for(path, sha):
    from hold_forecast import fit
    doc, packs = e.dataset(path, sha)
    raw = doc.get("sets", doc.get("packs"))
    train_ids = {s["session_id"] for s in raw["cal"][TRAIN_START:]}
    test_ids = {s["session_id"] for name, sessions in raw.items()
                for s in (sessions[:TRAIN_START] if name == "cal" else sessions)}
    if not train_ids or train_ids & test_ids or len(train_ids) != len(packs["cal"]) - TRAIN_START:
        raise ValueError(f"Invalid training split: {path}")
    return fit(packs["cal"][TRAIN_START:]), len(train_ids)


def run(task):
    import hold_forecast
    from closed_loop import simulate

    spec, path, _ = task
    c = spec["case"]
    if spec["sources"] != sources() or c["pack"] == "cal" and c["n"] > TRAIN_START:
        raise ValueError("Source changed or training overlap")
    model, count = model_for(path, c["data_sha256"])
    seq = e.dataset(path, c["data_sha256"])[1][c["pack"]][:c["n"]]
    started = perf_counter_ns()
    predicted = model.apply(seq)
    predict_ms = (perf_counter_ns() - started) / 1e6
    for a, b in zip(seq, predicted, strict=True):
        for x, y in zip(a, b, strict=True):
            if (x.pages, x.gap, x.use) != (y.pages, y.gap, y.use) or y.estimate != model.predict(x.pages, x.gap, x.estimate):
                raise ValueError("Non-causal forecast or altered workload")
    out = simulate(predicted, c["capacity"], c["delta"], "Ours", profile="paired", mode="soft",
                   batch=16, refresh_on_return=True, **spec["options"])
    if (out["recoveries"] != 6 * c["n"] or out["peak_pages"] > c["capacity"]
            or out["J_us"] < 0 or out["sum_jct_us"] != out["J_us"] + sum(t.gap + t.use for s in seq for t in s)):
        raise ValueError(f"Invalid six-turn execution: {c}")
    out.pop("events")
    return dict(**out, train_sessions=count, predict_ms=predict_ms, **hold_forecast.errors(seq, predicted))


def cross_validate():
    """Four disjoint session folds. Only MAE is evaluated here, never test-set J."""
    import hold_forecast

    replay.select_main.verify_lock()
    rows = []
    for data in replay.select_main.SOURCES:
        cal, _ = replay.select_main.calibration(data)
        for fold in range(4):
            train = [s for i, s in enumerate(cal) if i % 4 != fold]
            val = cal[fold::4]
            fitted = hold_forecast.fit(train)
            rows.append(dict(data=data, fold=fold, train_sessions=len(train), eval_sessions=len(val),
                             **hold_forecast.errors(val, fitted.apply(val))))
    protocol = dict(scope="cv", sources=sources(), inputs=replay.select_main.RULE["input_hashes"],
                    folds=4, rule="session index modulo 4")
    key = e.digest(protocol)
    target = replay.HERE / "results" / ("cv-" + key[:12])
    target.mkdir(parents=True, exist_ok=True)
    replay.bench.write_csv(target / "folds.csv", rows)
    matrix.dump(target / "manifest.json", dict(**protocol, files={"folds.csv": e.sha(target / "folds.csv")}))
    print(target, flush=True)
    for data in replay.select_main.SOURCES:
        sample = [r for r in rows if r["data"] == data]
        print(data, *[round(sum(r[k]*r["observations"] for r in sample)/sum(r["observations"] for r in sample))
                      for k in ("baseline_mae_us", "forecast_mae_us")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scope", choices=("cv", "cal", "losses", "all"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if args.scope == "cv":
        cross_validate()
    else:
        replay.evaluate(args.scope, list(VARIANTS), args.jobs, worker=run, source_fn=sources, variants=VARIANTS)
