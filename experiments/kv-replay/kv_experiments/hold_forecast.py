"""Frozen session-balanced hold calibration for the ordered replay.

Fit on independent calibration sessions only. Online inference needs the
current prefix size, available tool-gap estimate and original hold prior.
"""

from bisect import bisect_right
from dataclasses import dataclass, replace
from statistics import median, quantiles


@dataclass(frozen=True)
class Buckets:
    cuts: tuple[float, ...]
    # Each session contributes one median per bucket it visits.
    stats: tuple[tuple[int, float], ...]

    def forecast(self, value: int, prior: int) -> float | None:
        count, center = self.stats[bisect_right(self.cuts, value)]
        if count < 4:
            return None
        return (8 * prior + count * center) / (8 + count)


def _buckets(calibration, attribute: str) -> Buckets:
    cuts = tuple(quantiles([getattr(t, attribute) for s in calibration for t in s], n=4))
    samples: list[list[float]] = [[] for _ in range(4)]
    for session in calibration:
        per_session: list[list[int]] = [[] for _ in range(4)]
        for turn in session:
            bucket = bisect_right(cuts, getattr(turn, attribute))
            per_session[bucket].append(turn.use)
        for group, values in zip(samples, per_session):
            if values:
                group.append(median(values))
    return Buckets(cuts, tuple((len(s), median(s) if s else 0.0) for s in samples))


@dataclass(frozen=True)
class Forecast:
    size_table: Buckets
    gap_table: Buckets

    def predict(self, pages: int, gap: int, estimate: int) -> int:
        """Equal-weight the supported marginal predictions. No joint sparse cells."""
        by_size = self.size_table.forecast(pages, estimate)
        by_gap = self.gap_table.forecast(gap, estimate)
        if by_size is None:
            return estimate if by_gap is None else round(by_gap)
        if by_gap is None:
            return round(by_size)
        return round((by_size + by_gap) / 2)

    def apply(self, sessions):
        """Retain the original records' simulator-only outcomes without using them for prediction."""
        return [
            [replace(t, estimate=self.predict(t.pages, t.gap, t.estimate)) for t in session]
            for session in sessions
        ]


def fit(calibration) -> Forecast:
    """The caller owns the ID split. For this protocol pass packs['cal'][32:]."""
    if len(calibration) < 4 or not all(calibration):
        raise ValueError("at least four nonempty independent training sessions required")
    return Forecast(_buckets(calibration, "pages"), _buckets(calibration, "gap"))


def errors(original, predictions):
    """Offline scoring only. Do not feed these outcomes back into predict()."""
    count = changed = baseline = forecast = 0
    for before, after in zip(original, predictions, strict=True):
        for t, p in zip(before, after, strict=True):
            if (t.pages, t.gap, t.use) != (p.pages, p.gap, p.use):
                raise ValueError("forecast changed a physical replay input")
            count += 1
            changed += int(t.estimate != p.estimate)
            baseline += abs(t.estimate - t.use)
            forecast += abs(p.estimate - t.use)
    if not count:
        raise ValueError("no observations to score")
    return dict(observations=count, changed=changed, baseline_mae_us=baseline / count,
                forecast_mae_us=forecast / count)
