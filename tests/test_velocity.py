from datetime import date

import duckdb
import pandas as pd
import pytest

from pitchline.features.velocity import rolling_velocity


def make_con(rows: list[tuple]) -> duckdb.DuckDBPyConnection:
    df = pd.DataFrame(
        rows,
        columns=["pitcher", "player_name", "game_date", "pitch_type", "release_speed"],
    )
    con = duckdb.connect()
    con.register("pitches_df", df)
    con.execute("CREATE TABLE pitches AS SELECT * FROM pitches_df")
    return con


def pitches(pitcher, day, pitch_type, speed, n):
    return [(pitcher, f"P{pitcher}", day, pitch_type, speed)] * n


def row(df, pitcher, day):
    return df[(df["pitcher"] == pitcher) & (df["game_date"] == pd.Timestamp(day))].iloc[
        0
    ]


def test_sinkerballers_are_included():
    # A pitcher who throws sinkers, not four-seamers, still gets a peak velocity.
    con = make_con(
        pitches(1, date(2025, 4, 1), "SI", 97.0, 10)
        + pitches(1, date(2025, 4, 1), "SL", 85.0, 10)
    )
    assert row(rolling_velocity(con), 1, date(2025, 4, 1))[
        "peak_velo"
    ] == pytest.approx(97.0)


def test_one_radar_glitch_does_not_set_the_peak():
    con = make_con(
        pitches(1, date(2025, 4, 1), "FF", 95.0, 19)
        + pitches(1, date(2025, 4, 1), "FF", 140.0, 1)
    )
    assert row(rolling_velocity(con), 1, date(2025, 4, 1))[
        "peak_velo"
    ] == pytest.approx(95.0)


def test_window_includes_day_29_but_not_day_30():
    # 30-day window: April 30 looks back to April 1 (29 days earlier); May 1 does not.
    con = make_con(
        pitches(1, date(2025, 4, 1), "FF", 99.0, 10)
        + pitches(1, date(2025, 4, 30), "FF", 90.0, 10)
        + pitches(1, date(2025, 5, 1), "FF", 90.0, 10)
    )
    df = rolling_velocity(con, days=30)
    assert row(df, 1, date(2025, 4, 30))["rolling_pitches"] == 20
    assert (
        row(df, 1, date(2025, 5, 1))["rolling_pitches"] == 20
    )  # April 30 + May 1 only
    assert row(df, 1, date(2025, 5, 1))["peak_velo"] == pytest.approx(90.0)


def test_pitchers_are_kept_separate():
    con = make_con(
        pitches(1, date(2025, 4, 1), "FF", 99.0, 10)
        + pitches(2, date(2025, 4, 1), "FF", 90.0, 10)
    )
    df = rolling_velocity(con)
    assert row(df, 1, date(2025, 4, 1))["peak_velo"] == pytest.approx(99.0)
    assert row(df, 2, date(2025, 4, 1))["peak_velo"] == pytest.approx(90.0)
    assert row(df, 2, date(2025, 4, 1))["rolling_pitches"] == 10


def test_pitches_without_a_speed_are_ignored():
    con = make_con(
        pitches(1, date(2025, 4, 1), "FF", 95.0, 10)
        + pitches(1, date(2025, 4, 1), "FF", None, 5)
    )
    r = row(rolling_velocity(con), 1, date(2025, 4, 1))
    assert r["rolling_pitches"] == 10
    assert r["peak_velo"] == pytest.approx(95.0)


@pytest.mark.parametrize("bad", [{"days": 0}, {"percentile": 0}, {"percentile": 1.5}])
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        rolling_velocity(duckdb.connect(), **bad)
