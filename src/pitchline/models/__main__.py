"""Train and evaluate the Stuff+ model from one command.

Usage:
    uv run python -m pitchline.models train
    uv run python -m pitchline.models train --version v2
    uv run python -m pitchline.models train --train-season 2024 --test-season 2025
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import duckdb

from pitchline.features.pitch_shape import build_features, load_pitches
from pitchline.ingest.load import DB_PATH
from pitchline.models import stuff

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Pitchline Stuff+ model.")
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train on one season, test on a later one")
    t.add_argument("--train-season", type=int, default=2024)
    t.add_argument("--test-season", type=int, default=2025)
    t.add_argument("--version", choices=stuff.VERSIONS, default="v1")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    run_training(con, args.train_season, args.test_season, args.version)


if __name__ == "__main__":
    main()
