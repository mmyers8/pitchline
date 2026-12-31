"""Train and evaluate either model from one command.

Usage:
    uv run python -m pitchline.models train
    uv run python -m pitchline.models train --version v2
    uv run python -m pitchline.models train --train-season 2024 --test-season 2025
    uv run python -m pitchline.models train-whiff
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import duckdb

from pitchline.features.pitch_shape import NOT_GRADED, build_features, load_pitches
from pitchline.ingest.load import DB_PATH
from pitchline.models import stuff, whiff

MODEL_DIR = Path("artifacts")
METRICS_DIR = Path("reports")


def run_training(
    con: duckdb.DuckDBPyConnection,
    train_season: int,
    test_season: int,
    version: str = "v1",
    model_dir: Path = MODEL_DIR,
    metrics_dir: Path = METRICS_DIR,
) -> dict[str, object]:
    if test_season <= train_season:
        raise ValueError("the test season must come after the training season")
    pitches = load_pitches(con, train_season, test_season)
    features, dropped = build_features(pitches)
    train_df = features[features["season"] == train_season]
    test_df = features[features["season"] == test_season]

    model = stuff.train(train_df, version=version)
    metrics: dict[str, object] = {
        "version": version,
        "train_season": train_season,
        "test_season": test_season,
        **stuff.evaluate(model, train_df, test_df),
        "dropped_rows": dropped,
    }

    stuff.save(model, model_dir / f"stuff_{version}.joblib")
    metrics_path = metrics_dir / f"stuff_{version}_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")

    scored = test_df.assign(
        stuff_plus=stuff.to_stuff_plus(model, stuff.predict(model, test_df))
    )
    top = (
        scored.groupby(["player_name", "pitch_type"])["stuff_plus"]
        .agg(["mean", "size"])
        .query("size >= 300")
        .sort_values("mean", ascending=False)
        .head(10)
        .round(1)
    )
    print(json.dumps(metrics, indent=2))
    print(f"\nTop Stuff+ pitches of {test_season} (300+ thrown):\n{top.to_string()}")
    return metrics


def run_whiff_training(
    con: duckdb.DuckDBPyConnection,
    train_season: int,
    test_season: int,
    model_dir: Path = MODEL_DIR,
    metrics_dir: Path = METRICS_DIR,
) -> dict[str, object]:
    if test_season <= train_season:
        raise ValueError("the test season must come after the training season")
    pitches = load_pitches(con, train_season, test_season)
    pitches = pitches[
        pitches["pitch_type"].notna() & ~pitches["pitch_type"].isin(NOT_GRADED)
    ]
    season = pitches["game_date"].dt.year

    model = whiff.train(pitches[season == train_season])
    metrics: dict[str, object] = {
        "train_season": train_season,
        "test_season": test_season,
        **whiff.evaluate(model, pitches[season == test_season]),
    }
    whiff.save(model, model_dir / "whiff_v1.joblib")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(metrics, indent=2)
    (metrics_dir / "whiff_v1_metrics.json").write_text(text + "\n")
    print(text)

    # The league rate is what each estimate is pulled toward
    rates = model.rates.assign(league_rate=model.rates["pitch_type"].map(model.league))
    columns = ["player_name", "pitch_type", "swings", "raw_rate", "league_rate"]
    columns += ["whiff_rate", "low", "high"]
    small = rates[rates["swings"].between(10, 40)].nlargest(3, "raw_rate")
    large = rates.nlargest(3, "swings")
    print("\nSmall samples move a lot:")
    print(small[columns].round(3).to_string(index=False))
    print("\nLarge samples barely move:")
    print(large[columns].round(3).to_string(index=False))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Pitchline models.")
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="Stuff+: train on one season, test on a later one")
    w = sub.add_parser("train-whiff", help="hierarchical whiff-rate model")
    for command in (t, w):
        command.add_argument("--train-season", type=int, default=2024)
        command.add_argument("--test-season", type=int, default=2025)
    t.add_argument("--version", choices=stuff.VERSIONS, default="v1")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    if args.command == "train-whiff":
        run_whiff_training(con, args.train_season, args.test_season)
    else:
        run_training(con, args.train_season, args.test_season, args.version)


if __name__ == "__main__":
    main()
