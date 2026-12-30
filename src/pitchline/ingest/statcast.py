"""Pull Statcast pitch data and save it as Parquet, one folder per game date."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pitchline.ingest.checks import quarantine_bad_pitches

RAW_DIR = Path("data/raw/statcast")


def fetch(start: str, end: str) -> pd.DataFrame:
    """Download every pitch thrown between two dates (YYYY-MM-DD, inclusive)."""
    from pybaseball import cache, statcast

    cache.enable()  # re-runs read from a local cache instead of the website
    df = statcast(start_dt=start, end_dt=end)
    if "game_type" in df.columns:
        df = df[df["game_type"] == "R"]  # regular season only: no spring training
    return df


# Whole-number ID and count columns. Every other number is stored as a decimal,
# so a column never flips between integer and decimal from one day to the next.
INT_COLUMNS = [
    "game_pk",
    "at_bat_number",
    "pitch_number",
    "pitcher",
    "batter",
    "balls",
    "strikes",
    "outs_when_up",
    "inning",
]


def standardize_types(df: pd.DataFrame) -> pd.DataFrame:
    """Give every numeric column the same type in every file."""
    df = df.copy()
    for col in df.select_dtypes("number").columns:
        df[col] = df[col].astype("Int64" if col in INT_COLUMNS else "float64")
    return df


def save(df: pd.DataFrame, raw_dir: Path = RAW_DIR) -> list[Path]:
    """Write one Parquet file per game date. Re-running a date replaces it."""
    df = standardize_types(df)
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.date.astype(str)
    written = []
    for day, part in df.groupby("game_date"):
        folder = raw_dir / f"game_date={day}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "pitches.parquet"
        part.drop(columns="game_date").to_parquet(path, index=False)
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Statcast pitches.")
    parser.add_argument("--start", required=True, help="first date, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="last date, YYYY-MM-DD")
    args = parser.parse_args()

    df = quarantine_bad_pitches(
        fetch(args.start, args.end), label=f"{args.start}_to_{args.end}"
    )
    paths = save(df)
    print(f"Saved {len(df):,} pitches across {len(paths)} game dates to {RAW_DIR}/")


if __name__ == "__main__":
    main()
