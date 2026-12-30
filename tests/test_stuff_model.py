from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pitchline.features.pitch_shape import build_features
from pitchline.models import stuff


def fake_season(year: int, n: int = 6000, seed: int = 0) -> pd.DataFrame:
    """Fake pitches where faster, higher-riding pitches really are better."""
    rng = np.random.default_rng(seed)
    pitchers = rng.integers(1, 41, n)
    pitch_type = rng.choice(["FF", "SL", "CH"], n, p=[0.5, 0.3, 0.2])
    base_speed = np.select([pitch_type == "FF", pitch_type == "SL"], [95.0, 86.0], 85.0)
    speed = base_speed + rng.normal(0, 1.5, n) + (pitchers % 5)
    rise = np.where(pitch_type == "FF", 1.3, 0.2) + rng.normal(0, 0.2, n)
    days = rng.integers(0, 180, n)
    run_value = -0.02 * (speed - 90) - 0.05 * rise + rng.normal(0, 0.2, n)
    return pd.DataFrame(
        {
            "game_date": pd.Timestamp(f"{year}-04-01")
            + pd.to_timedelta(days, unit="D"),
            "game_pk": days,
            "at_bat_number": 1,
            "pitch_number": np.arange(n),
            "pitcher": pitchers,
            "player_name": [f"Pitcher {p}" for p in pitchers],
            "p_throws": np.where(pitchers % 3 == 0, "L", "R"),
            "pitch_type": pitch_type,
            "description": rng.choice(["ball", "called_strike", "swinging_strike"], n),
            "delta_run_exp": run_value,
            "balls": rng.integers(0, 4, n),
            "strikes": rng.integers(0, 3, n),
            "release_speed": speed,
            "release_spin_rate": rng.normal(2300, 150, n),
            "spin_axis": rng.uniform(150, 250, n),
            "pfx_x": rng.normal(-0.5, 0.4, n),
            "pfx_z": rise,
            "release_pos_x": rng.normal(-1.8, 0.3, n),
            "release_pos_z": rng.normal(5.9, 0.2, n),
            "release_extension": rng.normal(6.4, 0.3, n),
        }
    )


@pytest.fixture(scope="module")
def seasons() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, _ = build_features(fake_season(2024, seed=1))
    test_df, _ = build_features(fake_season(2025, seed=2))
    return train_df, test_df


@pytest.fixture(scope="module")
def model(seasons: tuple[pd.DataFrame, pd.DataFrame]) -> stuff.StuffModel:
    return stuff.train(seasons[0], max_trees=300)


def test_same_seed_gives_identical_predictions(
    seasons: tuple[pd.DataFrame, pd.DataFrame], model: stuff.StuffModel
) -> None:
    again = stuff.train(seasons[0], max_trees=300)
    test_df = seasons[1]
    np.testing.assert_array_equal(
        stuff.predict(model, test_df), stuff.predict(again, test_df)
    )


def test_the_seed_is_actually_used(seasons: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    a = stuff.train(seasons[0], seed=1, max_trees=300)
    b = stuff.train(seasons[0], seed=2, max_trees=300)
    assert not np.array_equal(
        stuff.predict(a, seasons[1]), stuff.predict(b, seasons[1])
    )


def test_stuff_plus_is_centered_on_the_training_season(
    seasons: tuple[pd.DataFrame, pd.DataFrame], model: stuff.StuffModel
) -> None:
    scores = stuff.to_stuff_plus(model, stuff.predict(model, seasons[0]))
    assert scores.mean() == pytest.approx(100, abs=0.01)
    assert scores.std() == pytest.approx(10, abs=0.01)


def test_faster_pitch_grades_higher(
    seasons: tuple[pd.DataFrame, pd.DataFrame], model: stuff.StuffModel
) -> None:
    slow = seasons[1].head(200).copy()
    fast = slow.assign(
        release_speed=slow["release_speed"] + 4, velo_diff=slow["velo_diff"] + 4
    )
    slow_score = stuff.to_stuff_plus(model, stuff.predict(model, slow)).mean()
    fast_score = stuff.to_stuff_plus(model, stuff.predict(model, fast)).mean()
    assert fast_score > slow_score


def test_evaluate_reports_every_metric_and_beats_the_baseline(
    seasons: tuple[pd.DataFrame, pd.DataFrame], model: stuff.StuffModel
) -> None:
    metrics = stuff.evaluate(model, *seasons, min_pitches=20, min_pitcher_pitches=50)
    expected = {
        "n_train",
        "n_test",
        "best_iteration",
        "rmse_model",
        "rmse_league_average",
        "rmse_pitch_type_average",
        "pitch_types_graded",
        "pitchers_graded",
        "corr_first_half_vs_second_half",
        "corr_pitch_type_stuff_vs_whiff_rate",
        "corr_pitch_type_stuff_vs_run_value_prevented",
        "corr_pitcher_stuff_vs_whiff_rate",
        "corr_pitcher_stuff_vs_run_value_prevented",
    }
    assert set(metrics) == expected
    assert metrics["rmse_model"] < metrics["rmse_league_average"]
    assert metrics["corr_pitcher_stuff_vs_run_value_prevented"] > 0


def test_saved_model_predicts_the_same(
    seasons: tuple[pd.DataFrame, pd.DataFrame], model: stuff.StuffModel, tmp_path: Path
) -> None:
    path = tmp_path / "stuff.joblib"
    stuff.save(model, path)
    loaded = stuff.load(path)
    np.testing.assert_array_equal(
        stuff.predict(model, seasons[1]), stuff.predict(loaded, seasons[1])
    )


def test_v2_target_is_the_average_for_that_outcome_and_count() -> None:
    reference = pd.DataFrame(
        {
            "description": ["foul", "foul", "ball", "blocked_ball", "foul"],
            "balls": [0, 0, 0, 0, 1],
            "strikes": [0, 0, 0, 0, 1],
            "delta_run_exp": [-0.02, -0.06, 0.03, 0.05, -0.10],
        }
    )
    new = pd.DataFrame(
        {
            # same count; merged with ball; count never seen; outcome never seen
            "description": ["foul", "blocked_ball", "foul", "pitchout"],
            "balls": [0, 0, 3, 0],
            "strikes": [0, 0, 2, 0],
            "delta_run_exp": [9.0, 9.0, 9.0, 9.0],  # must be ignored
        },
        index=[7, 3, 5, 1],
    )
    out = stuff.outcome_average(reference, new)
    assert list(out.index) == [7, 3, 5, 1]
    assert out.tolist() == pytest.approx([-0.04, 0.04, -0.06, -0.02])


def test_v2_never_learns_from_the_held_back_days(
    seasons: tuple[pd.DataFrame, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    references = []
    original = stuff.outcome_average

    def spy(reference: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
        references.append(reference["game_date"].max())
        return original(reference, df)

    monkeypatch.setattr(stuff, "outcome_average", spy)
    stuff.train(seasons[0], max_trees=5, version="v2")
    cutoff = seasons[0]["game_date"].max() - pd.Timedelta(days=30)
    assert len(references) == 2
    assert max(references) <= cutoff


def test_versions_differ_and_unknown_ones_are_refused(
    seasons: tuple[pd.DataFrame, pd.DataFrame], model: stuff.StuffModel
) -> None:
    v2 = stuff.train(seasons[0], max_trees=300, version="v2")
    assert not np.array_equal(
        stuff.predict(model, seasons[1]), stuff.predict(v2, seasons[1])
    )
    with pytest.raises(ValueError, match="version"):
        stuff.train(seasons[0], version="v3")
