"""Input windows (dong x day samples) and the two evaluation protocols.

Protocols (same definitions as dsds_data_up/code/eval_utils.py):
  split11 : train on every sample dated <= split11.train_end, test every later sample, one fold.
  pooled  : train on the previous `train_months`, test the next `test_months`; move both windows
            by test_months from `test_start` to the data end. The out-of-fold predictions are pooled
            and scored once (per-fold scores are kept too). expanding: true fixes the train start.
Both protocols test the same rows (2025 by default), so their scores are directly comparable.
"""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data import KST

REDUCERS = {"sum": np.nansum, "mean": np.nanmean, "min": np.nanmin, "max": np.nanmax}
STRATEGIES = ("split11", "pooled")


class Windows:
    """One sample per (dong, date): the previous `days` days of weather (+ image) channels.

    horizon 1: days d-days..d-1 predict date d; horizon 0 also includes date d.
    """

    def __init__(self, frame, features, days, horizon, image=None):
        if horizon not in (0, 1) or days < 1:
            raise ValueError("Invalid horizon or lookback")
        self.features = features
        self.days = days
        self.horizon = horizon
        self.channels = list(features)
        self.regions = []
        samples = []
        if image is not None:
            channels, daily = image
            self.channels += channels
            frame = frame.merge(daily, on=["dong_code", "date"], how="left", validate="1:1")
        excluded = 0
        for code, region in frame.sort_values(["dong_code", "date"]).groupby("dong_code", sort=False):
            dates = pd.date_range(region.date.min(), region.date.max(), freq="D")
            data = region.set_index("date").reindex(dates)
            matrix = data[self.channels].to_numpy(dtype=np.float32)
            idx = np.arange(days - 1 + horizon, len(dates))
            excluded += min(len(dates), days - 1 + horizon)
            meta = data.drop(columns=self.channels).iloc[idx].copy()
            meta["dong_code"] = code
            meta["sample_date"] = dates[idx]
            meta["sample_id"] = [f"{code}|{day.date()}" for day in dates[idx]]
            meta["region"] = len(self.regions)
            meta["position"] = idx - horizon
            samples.append(meta)
            self.regions.append(matrix)
        if not samples or not any(len(x) for x in samples):
            raise ValueError("No samples after the lookback")
        self.samples = pd.concat(samples, ignore_index=True)
        self.samples["target_observed"] = self.samples.damage_occurrence.notna()
        self.samples["damage_state"] = np.select([
            self.samples.damage_occurrence.eq(1).fillna(False).to_numpy(dtype=bool),
            self.samples.damage_flag.eq(1).fillna(False).to_numpy(dtype=bool),
            self.samples.damage_flag.eq(0).fillna(False).to_numpy(dtype=bool)],
            ["damage_onset", "ongoing_damage", "no_damage"], default="unknown")
        if "event_id" not in self.samples:
            self.samples["event_id"] = None
        self.excluded_lookback = excluded
        # every dong's day matrix stacked into one array, so windows are cut with one fancy-index gather
        self.flat = np.concatenate(self.regions)
        self.offsets = np.r_[0, np.cumsum([len(r) for r in self.regions])[:-1]]
        self.ends = self.offsets[self.samples.region.to_numpy()] + self.samples.position.to_numpy()
        self.steps = np.arange(-days + 1, 1)

    def gather(self, flat, indices):
        """Rows `flat` (stacked day vectors aligned with self.flat) -> windows (N, channels, days)."""
        idx = self.ends[np.asarray(indices, dtype=int)][:, None] + self.steps
        return np.ascontiguousarray(flat[idx].transpose(0, 2, 1))

    def sequence(self, indices):
        return self.gather(self.flat, indices)

    def tabular(self, indices, representation):
        if representation not in {"lag", "statistics"}:
            raise ValueError("representation must be lag or statistics")
        batches, names = [], []
        for start in range(0, len(indices), 65536):
            sequence = self.sequence(indices[start:start+65536])
            if representation == "lag":
                names = [f"{col}_lag_{lag}" for col in self.channels
                         for lag in range(self.days - 1 + self.horizon, self.horizon - 1, -1)]
                batches.append(sequence.reshape(len(sequence), -1))
                continue
            values, names = [], []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                for i, col in enumerate(self.channels):
                    seq = sequence[:, i]
                    count = np.isfinite(seq).sum(axis=1)
                    for reducer in self.features.get(col, ["mean"]):
                        values.append(np.where(count > 0, REDUCERS[reducer](seq, axis=1), np.nan))
                        names.append(f"{col}_{reducer}")
                    values.append(count)
                    names.append(f"{col}_valid_count")
            batches.append(np.column_stack(values))
        return np.concatenate(batches), names


@dataclass
class Fold:
    number: int
    train: np.ndarray
    test: np.ndarray
    test_start: pd.Timestamp
    test_end: pd.Timestamp  # exclusive


def kst(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize(KST) if stamp.tzinfo is None else stamp.tz_convert(KST)


def fold(samples, number, start, stop, train_from=None):
    """Train: labelled samples before `start` (from `train_from` if given). Test: labelled samples in [start, stop)."""
    dates, known = samples.sample_date, samples.target_observed
    train = known & dates.lt(start)
    if train_from is not None:
        train &= dates.ge(train_from)
    test = known & dates.ge(start) & dates.lt(stop)
    return Fold(number, np.flatnonzero(train), np.flatnonzero(test), start, stop)


def split_plan(samples, strategy, cfg):
    end = samples.sample_date.max() + pd.Timedelta(days=1)
    if strategy == "split11":
        start = kst(cfg["split11"]["train_end"]) + pd.Timedelta(days=1)
        return [fold(samples, 1, start, end)]
    if strategy == "pooled":
        spec = cfg["pooled"]
        start, plan = kst(spec["test_start"]), []
        while start < end:
            stop = min(start + pd.DateOffset(months=spec["test_months"]), end)
            lower = None if spec["expanding"] else start - pd.DateOffset(months=spec["train_months"])
            plan.append(fold(samples, len(plan) + 1, start, stop, lower))
            start = stop
        return plan
    raise ValueError(f"Unknown split strategy {strategy}; use one of {STRATEGIES}")
