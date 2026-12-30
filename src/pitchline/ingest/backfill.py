"""Download whole seasons, one month at a time: uv run python -m pitchline.ingest.backfill 2024 2025"""

import calendar
import sys

from pitchline.ingest.checks import BatchRejected, quarantine_bad_pitches
from pitchline.ingest.statcast import fetch, save


def backfill(season: int) -> list[str]:
    """Load a season month by month. Returns the months that were rejected."""
    rejected = []
    for month in range(3, 11):  # March through October
        last_day = calendar.monthrange(season, month)[1]
        start, end = f"{season}-{month:02d}-01", f"{season}-{month:02d}-{last_day}"
        df = fetch(start, end)
        if df.empty:
            print(f"{start} to {end}: no regular-season games, skipped")
            continue
        try:
            df = quarantine_bad_pitches(df, label=f"{start}_to_{end}")
        except BatchRejected as err:
            print(f"{start} to {end}: REJECTED, nothing saved. {err}")
            rejected.append(f"{start} to {end}")
            continue
        save(df)
        print(f"{start} to {end}: saved {len(df):,} pitches")
    return rejected


if __name__ == "__main__":
    failed = [month for season in sys.argv[1:] for month in backfill(int(season))]
    if failed:
        sys.exit(f"{len(failed)} month(s) rejected: {', '.join(failed)}")
