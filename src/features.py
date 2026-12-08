"""Leakage-safe feature engineering: features at year t, target = dropout at t+1."""
from __future__ import annotations

import pandas as pd

FEATURES = [
    "dtp1", "dtp3", "dropout", "gap",
    "dropout_lag1", "dropout_lag2", "dropout_delta1",
    "dtp1_delta1", "dtp3_delta1", "dtp3_trend2",
    "dropout_roll3_mean", "dropout_roll3_std", "dropout_expanding_mean",
    "dropout_max_to_date", "years_observed",
]
TARGET = "dropout_next"


def _one_country(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("year")
    full = pd.RangeIndex(g["year"].min(), g["year"].max() + 1, name="year")
    g = g.set_index("year").reindex(full)       # explicit gaps -> NaN, so shifts are calendar-correct
    out = pd.DataFrame(index=full)
    out["dtp1"], out["dtp3"] = g["DTP1_coverage"], g["DTP3_coverage"]
    out["dropout"], out["gap"] = g["DTP_dropout_percent"], g["coverage_gap_pp"]
    out["dropout_lag1"], out["dropout_lag2"] = out["dropout"].shift(1), out["dropout"].shift(2)
    out["dropout_delta1"] = out["dropout"] - out["dropout_lag1"]
    out["dtp1_delta1"] = out["dtp1"] - out["dtp1"].shift(1)
    out["dtp3_delta1"] = out["dtp3"] - out["dtp3"].shift(1)
    out["dtp3_trend2"] = (out["dtp3"] - out["dtp3"].shift(2)) / 2
    roll = out["dropout"].rolling(3, min_periods=2)
    out["dropout_roll3_mean"], out["dropout_roll3_std"] = roll.mean(), roll.std()
    out["dropout_expanding_mean"] = out["dropout"].expanding().mean()   # data up to t only
    out["dropout_max_to_date"] = out["dropout"].expanding().max()
    out["years_observed"] = out["dropout"].notna().cumsum()
    out[TARGET] = out["dropout"].shift(-1)                              # t+1 (NaN for last year)
    out["iso3"] = g["iso3"].dropna().iloc[0]
    out["country"] = g["country"].dropna().iloc[0]
    return out.reset_index()


def build_feature_table(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per country-year with features and (where known) the next-year target."""
    p = panel.dropna(subset=["year"]).copy()
    p["year"] = p["year"].astype(int)
    parts = [_one_country(g) for _, g in p.groupby("iso3", sort=True)]
    return pd.concat(parts, ignore_index=True)


def split_supervised_latest(table: pd.DataFrame):
    """(rows with a known target, latest-year rows to score)."""
    sup = table.dropna(subset=[TARGET, "dropout"]).reset_index(drop=True)
    latest_year = int(table["year"].max())
    latest = table[(table["year"] == latest_year) & table["dropout"].notna()].reset_index(drop=True)
    return sup, latest
