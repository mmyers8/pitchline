"""Pitch-shape features for the Stuff+ model.

Stuff+ grades a pitch on its physical traits alone: how hard it is thrown, how it
spins, how it moves, where it is released, and how it differs from the pitcher's
primary fastball. Location, count and batter are left out on purpose.

Left-handers are mirrored so that "arm side" means the same thing for everyone.
"""

from __future__ import annotations

import logging

import duckdb
import pandas as pd

log = logging.getLogger(__name__)

FASTBALLS = ("FF", "SI", "FC")  # four-seam, sinker, cutter
# Not real pitches for grading: pitchouts, unknown, position-player lobs, eephus
NOT_GRADED = ("PO", "UN", "FA", "EP")
# A pitcher-season with no fastball and fewer pitches than this is treated as a
# position player. The most any position player threw in 2024-2025 was 170.
MIN_PITCHES_NO_FASTBALL = 250

RAW = [
    "release_speed",
    "release_spin_rate",
    "spin_axis",
    "pfx_x",
    "pfx_z",
    "release_pos_x",
    "release_pos_z",
    "release_extension",
]
DIFFS = ["velo_diff", "pfx_x_diff", "pfx_z_diff"]
FEATURES = RAW + DIFFS

LOAD_SQL = f"""
    SELECT CAST(game_date AS DATE) AS game_date, game_pk, at_bat_number, pitch_number,
           pitcher, player_name, p_throws, pitch_type, description, delta_run_exp,
           balls, strikes,
           {", ".join(RAW)}
    FROM pitches
    WHERE year(CAST(game_date AS DATE)) BETWEEN $first AND $last
"""


def load_pitches(
    con: duckdb.DuckDBPyConnection, first_season: int, last_season: int
) -> pd.DataFrame:
    """Every pitch from 'first_season' through 'last_season', with the columns we need."""
    params = {"first": first_season, "last": last_season}
    return con.execute(LOAD_SQL, params).df()


def build_features(pitches: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean the pitches and add the model's features.

    Returns the feature table and a count of the rows dropped at each step, so
    nothing disappears silently.
    """
    df = pitches.copy()
    df["season"] = pd.to_datetime(df["game_date"]).dt.year
    dropped: dict[str, int] = {}

    # 1. Rows that can't be graded
    bad_type = df["pitch_type"].isna() | df["pitch_type"].isin(NOT_GRADED)
    dropped["not_a_graded_pitch_type"] = int(bad_type.sum())
    df = df[~bad_type]

    missing = df[RAW + ["delta_run_exp"]].isna().any(axis=1)
    dropped["missing_physics_or_target"] = int(missing.sum())
    df = df[~missing]

    # 2. Mirror left-handers so arm side is positive for everyone
    lefty = df["p_throws"] == "L"
    df.loc[lefty, "pfx_x"] = -df.loc[lefty, "pfx_x"]
    df.loc[lefty, "release_pos_x"] = -df.loc[lefty, "release_pos_x"]
    df.loc[lefty, "spin_axis"] = 360 - df.loc[lefty, "spin_axis"]

    # 3. Each pitcher-season's reference fastball
    ref = reference_pitches(df)
    no_ref = ~df.set_index(["pitcher", "season"]).index.isin(ref.index)
    dropped["likely_position_player"] = int(no_ref.sum())
    df = df[~no_ref]

    # 4. Differences from that fastball
    df = df.join(ref, on=["pitcher", "season"])
    df["velo_diff"] = df["release_speed"] - df["fb_speed"]
    df["pfx_x_diff"] = df["pfx_x"] - df["fb_pfx_x"]
    df["pfx_z_diff"] = df["pfx_z"] - df["fb_pfx_z"]
    df = df.drop(columns=["fb_speed", "fb_pfx_x", "fb_pfx_z"])

    for reason, n in dropped.items():
        log.info("dropped %s rows: %s", f"{n:,}", reason)
    return df.reset_index(drop=True), dropped


def reference_pitches(df: pd.DataFrame) -> pd.DataFrame:
    """The pitch type each pitcher-season is compared against, with its averages.

    Normally his most-thrown four-seam, sinker or cutter. A pitcher with no
    fastball but a real workload is compared against his hardest pitch type, and
    named in a warning. One with no fastball and a small workload gets no row,
    which drops him as a likely position player.
    """
    by_type = (
        df.groupby(["pitcher", "season", "pitch_type"])
        .agg(
            n=("release_speed", "size"),
            fb_speed=("release_speed", "mean"),
            fb_pfx_x=("pfx_x", "mean"),
            fb_pfx_z=("pfx_z", "mean"),
            player_name=("player_name", "first"),
        )
        .reset_index()
    )
    by_type["is_fastball"] = by_type["pitch_type"].isin(FASTBALLS)
    total = by_type.groupby(["pitcher", "season"])["n"].transform("sum")
    has_fastball = by_type.groupby(["pitcher", "season"])["is_fastball"].transform(
        "any"
    )

    fastballs = by_type[by_type["is_fastball"]].sort_values("n", ascending=False)
    primary = fastballs.drop_duplicates(["pitcher", "season"])

    no_fb = by_type[~has_fastball & (total >= MIN_PITCHES_NO_FASTBALL)]
    hardest = no_fb.sort_values("fb_speed", ascending=False).drop_duplicates(
        ["pitcher", "season"]
    )
    for row in hardest.itertuples():
        log.warning(
            "%s (%s) threw no fastball: comparing against his hardest pitch, %s",
            row.player_name,
            row.season,
            row.pitch_type,
        )

    ref = pd.concat([primary, hardest])
    return ref.set_index(["pitcher", "season"])[["fb_speed", "fb_pfx_x", "fb_pfx_z"]]
