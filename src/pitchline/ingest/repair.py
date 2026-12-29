"""One-time fix: rewrite saved Parquet files so every file uses the same column types."""

from pathlib import Path

import pandas as pd

from pitchline.ingest.statcast import RAW_DIR, standardize_types

files = sorted(Path(RAW_DIR).glob("*/pitches.parquet"))
for path in files:
    standardize_types(pd.read_parquet(path)).to_parquet(path, index=False)
print(f"Rewrote {len(files)} files with consistent column types")
