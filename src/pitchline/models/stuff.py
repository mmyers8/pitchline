"""Stuff+: a LightGBM model that grades pitches on their physical traits.

The model predicts each pitch's run value ('delta_run_exp', positive = good for
the batter) from pitch shape alone. 'to_stuff_plus' turns that prediction into a
100-centered scale: 100 is league average, higher is better for the pitcher, and
every 10 points is one standard deviation. The scale is fixed by the training
season, so a later season is graded on the same curve.

Two versions differ only in what the model learns from:
- v1 learns from each pitch's actual run value.
- v2 learns from the average run value of the pitch's outcome in that count, which
  removes the luck of where a ball in play lands.
Both are evaluated against the actual run values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from pitchline.features.pitch_shape import FEATURES

TARGET = "delta_run_exp"
WHIFFS = ("swinging_strike", "swinging_strike_blocked")
VERSIONS = ("v1", "v2")
# Descriptions that mean the same thing for a pitch's value, merged for v2
SAME_OUTCOME = {
    "blocked_ball": "ball",
    "swinging_strike_blocked": "swinging_strike",
    "foul_tip": "swinging_strike",
    "missed_bunt": "swinging_strike",
    "foul_bunt": "foul",
    "bunt_foul_tip": "foul",
}
PARAMS: dict[str, Any] = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 200,  # at least 200 pitches per leaf: stops it fitting noise
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


@dataclass
class StuffModel:
    regressor: lgb.LGBMRegressor
    center: float  # mean predicted run value on the training season
    scale: float  # standard deviation of those predictions
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    best_iteration: int = 0


def train(
    df: pd.DataFrame,
    seed: int = 42,
    valid_days: int = 30,
    max_trees: int = 2000,
    version: str = "v1",
) -> StuffModel:
    """Fit on 'df', holding back its last 'valid_days' days for early stopping."""
    if version not in VERSIONS:
        raise ValueError(f"version must be one of {VERSIONS}, got {version!r}")
    df = df.sort_values("game_date")
    dates = pd.to_datetime(df["game_date"])
    cutoff = dates.max() - pd.Timedelta(days=valid_days)
    fit, valid = df[dates <= cutoff], df[dates > cutoff]
    fit_target, valid_target = fit[TARGET], valid[TARGET]
    if version == "v2":
        # Averages come from 'fit' only, so the held-back days stay unseen
        fit_target = outcome_average(fit, fit)
        valid_target = outcome_average(fit, valid)

    regressor = lgb.LGBMRegressor(n_estimators=max_trees, random_state=seed, **PARAMS)
    regressor.fit(
        fit[FEATURES],
        fit_target,
        eval_X=valid[FEATURES],
        eval_y=valid_target,
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    preds = regressor.predict(df[FEATURES])
    return StuffModel(
        regressor=regressor,
        center=float(np.mean(preds)),
        scale=float(np.std(preds)),
        best_iteration=int(regressor.best_iteration_ or max_trees),
    )


def outcome_average(reference: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
    """Average run value of each pitch's outcome in its count, learned from 'reference'.

    A count and outcome never seen in 'reference' gets that outcome's average over
    all counts, and an outcome never seen at all gets the overall average.
    """
    keys = ["balls", "strikes", "outcome"]
    ref = reference.assign(outcome=reference["description"].replace(SAME_OUTCOME))
    outcome = df["description"].replace(SAME_OUTCOME)

    by_count = ref.groupby(keys)[TARGET].mean().rename("average").reset_index()
    looked_up = df[["balls", "strikes"]].assign(outcome=outcome)
    average = looked_up.merge(by_count, on=keys, how="left")["average"]
    average.index = df.index
    by_outcome = outcome.map(ref.groupby("outcome")[TARGET].mean())
    return average.fillna(by_outcome).fillna(ref[TARGET].mean())


def predict(model: StuffModel, df: pd.DataFrame) -> np.ndarray:
    """Predicted run value of each pitch (positive = good for the batter)."""
    return np.asarray(model.regressor.predict(df[model.features]))


def to_stuff_plus(model: StuffModel, run_values: np.ndarray) -> np.ndarray:
    """Predicted run values on the Stuff+ scale: 100 average, higher is better."""
    return 100 + 10 * (model.center - run_values) / model.scale


def evaluate(
    model: StuffModel,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    min_pitches: int = 100,
    min_pitcher_pitches: int = 500,
) -> dict[str, float | int | None]:
    """Score the model on a later season.

    Pitch-level error is compared with two baselines. Because one pitch's result
    is mostly luck, the stronger checks use averages: is Stuff+ stable across the
    season, and does it line up with real run value and whiff rate, for each
    pitcher's pitch type and for each pitcher overall?
    """
    pred = predict(model, test_df)
    y = test_df[TARGET].to_numpy()
    league_avg = train_df[TARGET].mean()
    type_avg = train_df.groupby("pitch_type")[TARGET].mean()
    by_type = test_df["pitch_type"].map(type_avg).fillna(league_avg).to_numpy()

    scored = test_df.assign(
        stuff_plus=to_stuff_plus(model, pred),
        whiff=test_df["description"].isin(WHIFFS),
    )
    per_type = _averages(scored, ["pitcher", "pitch_type"], min_pitches)
    per_pitcher = _averages(scored, ["pitcher"], min_pitcher_pitches)
    halves = _half_season_stuff(scored, min_pitches // 2)

    # Higher Stuff+ should mean less run value allowed, so run value is flipped.
    return {
        "n_train": len(train_df),
        "n_test": len(test_df),
        "best_iteration": model.best_iteration,
        "rmse_model": _rmse(y, pred),
        "rmse_league_average": _rmse(y, np.full_like(y, league_avg)),
        "rmse_pitch_type_average": _rmse(y, by_type),
        "pitch_types_graded": len(per_type),
        "pitchers_graded": len(per_pitcher),
        "corr_first_half_vs_second_half": _corr(halves["first"], halves["second"]),
        "corr_pitch_type_stuff_vs_whiff_rate": _corr(
            per_type["stuff_plus"], per_type["whiff_rate"]
        ),
        "corr_pitch_type_stuff_vs_run_value_prevented": _corr(
            per_type["stuff_plus"], -per_type["run_value"]
        ),
        "corr_pitcher_stuff_vs_whiff_rate": _corr(
            per_pitcher["stuff_plus"], per_pitcher["whiff_rate"]
        ),
        "corr_pitcher_stuff_vs_run_value_prevented": _corr(
            per_pitcher["stuff_plus"], -per_pitcher["run_value"]
        ),
    }


def save(model: StuffModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: Path) -> StuffModel:
    """Load a model saved by 'save'. Only load files you made: joblib runs code."""
    model: StuffModel = joblib.load(path)
    return model


def _averages(scored: pd.DataFrame, keys: list[str], min_pitches: int) -> pd.DataFrame:
    """Mean Stuff+, run value and whiff rate per group with enough pitches."""
    table = scored.groupby(keys).agg(
        n=(TARGET, "size"),
        stuff_plus=("stuff_plus", "mean"),
        run_value=(TARGET, "mean"),
        whiff_rate=("whiff", "mean"),
    )
    return table[table["n"] >= min_pitches]


def _half_season_stuff(scored: pd.DataFrame, min_pitches: int) -> pd.DataFrame:
    """Mean Stuff+ per pitcher and pitch type, in each half of the season."""
    dates = pd.to_datetime(scored["game_date"])
    half = np.where(dates <= dates.median(), "first", "second")
    grouped = scored.assign(half=half).groupby(["pitcher", "pitch_type", "half"])
    stats = grouped["stuff_plus"].agg(["mean", "size"])
    stats = stats[stats["size"] >= min_pitches]
    means = stats["mean"].unstack("half").reindex(columns=["first", "second"])
    return means.dropna()


def _rmse(y: np.ndarray, pred: np.ndarray) -> float:
    return round(float(np.sqrt(np.mean((y - pred) ** 2))), 5)


def _corr(a: pd.Series, b: pd.Series) -> float | None:
    if len(a) < 3:
        return None
    value = float(a.corr(b))
    return None if np.isnan(value) else round(value, 3)
