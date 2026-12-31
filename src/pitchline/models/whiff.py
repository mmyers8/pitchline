"""Whiff rate per pitcher and pitch type, with small samples pulled toward average.

A pitcher who gets 8 whiffs on 12 swings is probably not a 67% whiff pitcher. This
hierarchical (partial pooling) model treats every pitcher's true rate for a pitch
type as one draw from that pitch type's league-wide spread. Pitchers with few
swings lean on the league, and pitchers with many swings speak for themselves.

Whiff rate here is whiffs per swing, not per pitch.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

WHIFFS = ("swinging_strike", "swinging_strike_blocked", "foul_tip")
SWINGS = (*WHIFFS, "foul", "hit_into_play")
KEYS = ["pitcher", "pitch_type"]


@dataclass
class WhiffModel:
    rates: pd.DataFrame  # one row per pitcher and pitch type, with its estimate
    league: pd.Series  # typical whiff rate per pitch type, for unseen pitchers
    diagnostics: dict[str, float]


def count_swings(pitches: pd.DataFrame) -> pd.DataFrame:
    """Swings and whiffs for each pitcher's pitch type."""
    swings = pitches[pitches["description"].isin(SWINGS)]
    swings = swings.assign(whiff=swings["description"].isin(WHIFFS))
    return (
        swings.groupby(KEYS)
        .agg(
            player_name=("player_name", "first"),
            swings=("whiff", "size"),
            whiffs=("whiff", "sum"),
        )
        .reset_index()
    )


def train(
    pitches: pd.DataFrame, seed: int = 42, draws: int = 1000, tune: int = 1000
) -> WhiffModel:
    """Fit the hierarchical model and summarize what it learned."""
    import arviz as az
    import pymc as pm

    counts = count_swings(pitches)
    type_index, types = pd.factorize(counts["pitch_type"], sort=True)
    coords = {"pitch_type": types, "row": np.arange(len(counts))}

    with pm.Model(coords=coords):
        # The league: a typical whiff rate and a spread, for each pitch type
        league = pm.Normal("league", mu=-1.0, sigma=1.0, dims="pitch_type")
        spread = pm.HalfNormal("spread", sigma=0.5, dims="pitch_type")
        # Each pitcher: how many spreads above or below the league he sits
        offset = pm.Normal("offset", mu=0.0, sigma=1.0, dims="row")
        rate = pm.Deterministic(
            "rate",
            pm.math.invlogit(league[type_index] + spread[type_index] * offset),
            dims="row",
        )
        pm.Binomial(
            "observed",
            n=counts["swings"].to_numpy(),
            p=rate,
            observed=counts["whiffs"].to_numpy(),
        )
        trace: Any = pm.sample(
            draws=draws,
            tune=tune,
            chains=4,
            target_accept=0.95,  # smaller, safer steps: avoids divergences
            random_seed=seed,
            progressbar=False,
        )

    posterior = trace.posterior
    samples = posterior["rate"].stack(sample=("chain", "draw")).to_numpy()
    counts["raw_rate"] = counts["whiffs"] / counts["swings"]
    counts["whiff_rate"] = samples.mean(axis=1)
    counts["low"], counts["high"] = np.quantile(samples, [0.05, 0.95], axis=1)

    typical = posterior["league"].mean(("chain", "draw")).to_numpy()
    r_hat = az.rhat(trace, var_names=["league", "spread"])
    return WhiffModel(
        rates=counts,
        league=pd.Series(1 / (1 + np.exp(-typical)), index=types, name="league_rate"),
        diagnostics={
            "max_r_hat": round(max(float(r_hat[v].max()) for v in r_hat.data_vars), 4),
            "divergences": int(trace.sample_stats["diverging"].sum()),
        },
    )


def predict(model: WhiffModel, pairs: pd.DataFrame) -> np.ndarray:
    """Expected whiff rate for each pitcher and pitch type in 'pairs'.

    A pitcher the model has never seen gets the league rate for that pitch type.
    """
    known = pairs[KEYS].merge(model.rates[[*KEYS, "whiff_rate"]], on=KEYS, how="left")
    league = known["pitch_type"].map(model.league).fillna(model.league.mean())
    return known["whiff_rate"].fillna(league).to_numpy(dtype=float)


def evaluate(
    model: WhiffModel, test_pitches: pd.DataFrame, min_swings: int = 50
) -> dict[str, float | int]:
    """Do this season's estimates predict next season better than raw rates do?

    Compares three guesses of next season's whiff rate for the same pitcher and
    pitch type: the pooled estimate, his raw rate, and the league rate.
    'small' covers pitchers with fewer than 50 swings in the training season.
    """
    actual = count_swings(test_pitches)
    actual = actual[actual["swings"] >= min_swings]
    both = actual.merge(
        model.rates[[*KEYS, "swings", "raw_rate", "whiff_rate"]],
        on=KEYS,
        suffixes=("_test", "_train"),
    )
    truth = both["whiffs"] / both["swings_test"]
    guesses = {
        "pooled": both["whiff_rate"],
        "raw": both["raw_rate"],
        "league": both["pitch_type"].map(model.league),
    }
    small = both["swings_train"] < 50
    result: dict[str, float | int] = {
        "pairs": len(both),
        "pairs_small": int(small.sum()),
    }
    for name, guess in guesses.items():
        error = (guess - truth) ** 2
        result[f"rmse_{name}"] = round(float(np.sqrt(error.mean())), 4)
        result[f"rmse_{name}_small"] = round(float(np.sqrt(error[small].mean())), 4)
    return result | model.diagnostics


def save(model: WhiffModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: Path) -> WhiffModel:
    """Load a model saved by 'save'. Only load files you made: joblib runs code."""
    model: WhiffModel = joblib.load(path)
    return model
