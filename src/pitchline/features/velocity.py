"""Rolling peak velocity per pitcher, for spotting velocity gains and drops over time.

Peak velocity is a high percentile of every pitch a pitcher threw in the window,
whatever the pitch type. That counts sinkerballers as well as four-seam pitchers,
does not shift when a pitcher changes his pitch mix, and is not set by one radar glitch.

Usage:
    uv run python -m pitchline.features.velocity                  # 30-day window, 90th percentile
    uv run python -m pitchline.features.velocity --days 14 --percentile 0.95
"""

from __future__ import annotations

import argparse

import duckdb
import pandas as pd

from pitchline.ingest.load import DB_PATH

ROLLING_PEAK_SQL = """
    WITH thrown AS (
        SELECT pitcher, player_name, CAST(game_date AS DATE) AS game_date, release_speed
        FROM pitches
        WHERE release_speed IS NOT NULL
    ),
    pitched_days AS (
        SELECT DISTINCT pitcher, game_date FROM thrown
    )
    SELECT d.pitcher,
           any_value(t.player_name) AS player_name,
           d.game_date,
           quantile_cont(t.release_speed, $percentile) AS peak_velo,
           count(*) AS rolling_pitches
    FROM pitched_days d
    JOIN thrown t
      ON t.pitcher = d.pitcher
     AND t.game_date BETWEEN d.game_date - ($days - 1) AND d.game_date
    GROUP BY d.pitcher, d.game_date
    ORDER BY d.pitcher, d.game_date
"""


def rolling_velocity(
    con: duckdb.DuckDBPyConnection, days: int = 30, percentile: float = 0.9
) -> pd.DataFrame:
    """Each pitcher's peak velocity over the trailing `days` calendar days.

    Returns one row per pitcher per game date he pitched, with the `percentile`
    of all his pitch speeds from that day and the `days - 1` days before it, and
    how many pitches that covers (`rolling_pitches`).
    """
    if days < 1:
        raise ValueError("days must be at least 1")
    if not 0 < percentile <= 1:
        raise ValueError("percentile must be between 0 and 1")
    params = {"days": int(days), "percentile": float(percentile)}
    return con.execute(ROLLING_PEAK_SQL, params).df()


def main() -> None:
    parser = argparse.ArgumentParser(description="Rolling peak velocity per pitcher.")
    parser.add_argument("--days", type=int, default=30, help="window length in days")
    parser.add_argument(
        "--percentile", type=float, default=0.9, help="peak percentile, 0-1"
    )
    args = parser.parse_args()

    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = rolling_velocity(con, args.days, args.percentile)
    latest = df.sort_values("game_date").groupby("pitcher").tail(1)
    latest = latest.rename(columns={"game_date": "last_pitched"})
    print(
        latest.sort_values("peak_velo", ascending=False).head(15).to_string(index=False)
    )


if __name__ == "__main__":
    main()
