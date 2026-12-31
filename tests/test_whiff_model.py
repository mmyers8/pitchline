from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pitchline.models import whiff


def swings(pitcher: int, whiffs: int, total: int, pitch_type: str = "SL") -> list[dict]:
    """'total' swings by one pitcher, of which 'whiffs' missed."""
    outcomes = ["swinging_strike"] * whiffs + ["foul"] * (total - whiffs)
    return [
        {
            "pitcher": pitcher,
            "player_name": f"Pitcher {pitcher}",
            "pitch_type": pitch_type,
            "description": outcome,
        }
        for outcome in outcomes
    ]


@pytest.fixture(scope="module")
def season() -> pd.DataFrame:
    """30 ordinary pitchers near 30%, plus a hot small sample and a real star."""
    rng = np.random.default_rng(0)
    rows = []
    for pitcher in range(1, 31):
        rows += swings(pitcher, int(rng.binomial(200, rng.normal(0.30, 0.04))), 200)
    rows += swings(100, 8, 12)  # 67% on 12 swings
    rows += swings(200, 500, 1000)  # 50% on 1,000 swings
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def model(season: pd.DataFrame) -> whiff.WhiffModel:
    return whiff.train(season, draws=300, tune=500)


def test_count_swings_ignores_pitches_nobody_swung_at() -> None:
    rows = swings(1, 2, 5)
    rows += [{**rows[0], "description": d} for d in ("ball", "called_strike")]
    counts = whiff.count_swings(pd.DataFrame(rows)).iloc[0]
    assert (counts["swings"], counts["whiffs"]) == (5, 2)


def test_small_samples_shrink_and_large_ones_barely_move(
    model: whiff.WhiffModel,
) -> None:
    rates = model.rates.set_index("pitcher")
    small, star = rates.loc[100], rates.loc[200]
    assert small["whiff_rate"] < 0.50  # from 0.67, pulled hard toward 0.30
    assert star["whiff_rate"] == pytest.approx(0.50, abs=0.02)
    assert small["high"] - small["low"] > star["high"] - star["low"]


def test_unseen_pitcher_gets_the_league_rate(model: whiff.WhiffModel) -> None:
    pairs = pd.DataFrame({"pitcher": [999, 200], "pitch_type": ["SL", "SL"]})
    guess = whiff.predict(model, pairs)
    assert guess[0] == pytest.approx(model.league["SL"])
    assert guess[1] > guess[0]


def test_pooled_beats_raw_on_new_data(model: whiff.WhiffModel) -> None:
    next_season = swings(100, 33, 100) + swings(200, 50, 100) + swings(1, 30, 100)
    metrics = whiff.evaluate(model, pd.DataFrame(next_season))
    assert metrics["pairs"] == 3
    assert metrics["pairs_small"] == 1
    assert metrics["rmse_pooled"] < metrics["rmse_raw"]


def test_same_seed_and_reload_give_the_same_answer(
    season: pd.DataFrame, model: whiff.WhiffModel, tmp_path: Path
) -> None:
    again = whiff.train(season, draws=300, tune=500)
    pd.testing.assert_frame_equal(model.rates, again.rates)
    whiff.save(model, tmp_path / "whiff.joblib")
    loaded = whiff.load(tmp_path / "whiff.joblib")
    pd.testing.assert_frame_equal(model.rates, loaded.rates)
