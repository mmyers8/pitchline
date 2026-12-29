"""Download whole seasons, one month at a time: uv run python -m pitchline.ingest.backfill 2024 2025"""

import calendar
import sys

from pitchline.ingest.checks import validate
from pitchline.ingest.statcast import fetch, save


def backfill(season: int) -> None:
    for month in range(3, 11):  # March through October
        last_day = calendar.monthrange(season, month)[1]
        start, end = f"{season}-{month:02d}-01", f"{season}-{month:02d}-{last_day}"
        df = validate(fetch(start, end))
        if df.empty:
            print(f"{start} to {end}: no regular-season games, skipped")
            continue
        save(df)
        print(f"{start} to {end}: saved {len(df):,} pitches")


if __name__ == "__main__":
    for season in sys.argv[1:]:
        backfill(int(season))
