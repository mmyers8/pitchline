import logging

import pandas as pd
import pytest

from pitchline.features.pitch_shape import FEATURES, build_features


def pitch(**overrides: object) -> dict[str, object]:
    """One plausible right-handed four-seam fastball; override any field."""
    row: dict[str, object] = {
        "game_date": "2024-05-01",
        "game_pk": 1,
        "at_bat_number": 1,
        "pitch_number": 1,
        "pitcher": 100,
        "player_name": "Starter, Sam",
        "p_throws": "R",
        "pitch_type": "FF",
        "description": "ball",
        "delta_run_exp": 0.05,
        "release_speed": 95.0,
        "release_spin_rate": 2300.0,
        "spin_axis": 210.0,
        "pfx_x": -0.6,
        "pfx_z": 1.3,
        "release_pos_x": -1.8,
        "release_pos_z": 5.9,
        "release_extension": 6.5,
    }
    row.update(overrides)
    return row


def test_lefties_are_mirrored() -> None:
    righty = pitch(pitcher=1)
    lefty = pitch(
        pitcher=2, p_throws="L", pfx_x=0.6, release_pos_x=1.8, spin_axis=150.0
    )
    out, _ = build_features(pd.DataFrame([righty, lefty]))
    by_pitcher = out.set_index("pitcher")
    for col in ["pfx_x", "release_pos_x", "spin_axis"]:
        assert by_pitcher.loc[2, col] == by_pitcher.loc[1, col]


def test_primary_fastball_is_the_most_thrown() -> None:
    rows = [pitch(pitch_type="SI", release_speed=93.0) for _ in range(3)]
    rows += [pitch(pitch_type="FF", release_speed=96.0) for _ in range(2)]
    rows += [pitch(pitch_type="CH", release_speed=85.0)]
    out, _ = build_features(pd.DataFrame(rows))
    changeup = out[out["pitch_type"] == "CH"].iloc[0]
    assert changeup["velo_diff"] == pytest.approx(85.0 - 93.0)  # against the sinker


def test_primary_fastball_differs_from_itself_by_zero_on_average() -> None:
    rows = [
        pitch(release_speed=v, pfx_z=z) for v, z in [(94, 1.2), (96, 1.4), (95, 1.3)]
    ]
    out, _ = build_features(pd.DataFrame(rows))
    for col in ["velo_diff", "pfx_x_diff", "pfx_z_diff"]:
        assert out[col].mean() == pytest.approx(0.0)


def test_reliever_with_no_fastball_uses_his_hardest_pitch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rows = [pitch(pitch_type="CH", release_speed=88.0) for _ in range(200)]
    rows += [pitch(pitch_type="SL", release_speed=84.0) for _ in range(100)]
    with caplog.at_level(logging.WARNING):
        out, dropped = build_features(pd.DataFrame(rows))
    assert len(out) == 300
    assert dropped["likely_position_player"] == 0
    assert out.loc[out["pitch_type"] == "SL", "velo_diff"].iloc[0] == pytest.approx(
        -4.0
    )
    assert "threw no fastball" in caplog.text


def test_position_player_is_left_out() -> None:
    rows = [pitch(pitcher=1, pitch_type="FF") for _ in range(10)]
    rows += [pitch(pitcher=2, pitch_type="CS", release_speed=60.0) for _ in range(30)]
    out, dropped = build_features(pd.DataFrame(rows))
    assert set(out["pitcher"]) == {1}
    assert dropped["likely_position_player"] == 30


def test_rows_that_cannot_be_graded_are_dropped_and_counted() -> None:
    rows = [pitch() for _ in range(5)]
    rows += [pitch(pitch_type=None), pitch(pitch_type="PO"), pitch(pitch_type="FA")]
    rows += [pitch(release_spin_rate=None), pitch(delta_run_exp=None)]
    out, dropped = build_features(pd.DataFrame(rows))
    assert len(out) == 5
    assert dropped["not_a_graded_pitch_type"] == 3
    assert dropped["missing_physics_or_target"] == 2
    assert out[FEATURES].notna().all().all()
