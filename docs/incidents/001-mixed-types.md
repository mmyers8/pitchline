# Incident 001: Column types drifted between daily Parquet files

**Date:** December 28, 2026
**Status:** Fixed, with a regression test
**Area:** Ingestion (`src/pitchline/ingest/statcast.py`)

## What happened

After backfilling the 2024 and 2025 seasons (369 daily Parquet files), reading all the days
together failed:

```
pyarrow.lib.ArrowInvalid: Float value 56.700000 was truncated converting to int64
```

It surfaced while building the week 2 test fixture with `pd.read_parquet("data/raw/statcast")`.

## Impact

- Any read across more than one day failed: building fixtures, loading DuckDB, and any
  future training job that needs a season of data.
- No bad data was saved. The files were intact; only their recorded column types disagreed.

## Root cause

Data is written one Parquet file per game date, and each file stores its own column types.
pandas infers a type per day: on a day when a numeric column held only whole numbers and no
missing values, it was saved as integer (`int64`); on another day the same column held a
decimal (56.7), so it was saved as `double`. When reading many files, pyarrow takes the schema
from the first file and fails when a later file holds a decimal in a column it treats as integer.

**Schema drift across partitions:** each file was valid on its own; together they were not.

## Fix

1. **Writer:** added `standardize_types()` to `save()`. ID and count columns (`game_pk`,
   `at_bat_number`, `pitch_number`, `pitcher`, `batter`, `balls`, `strikes`, `outs_when_up`,
   `inning`) are written as nullable integers (`Int64`); every other numeric column is written
   as `float64`, every day.
2. **Existing data:** a one-time script, `python -m pitchline.ingest.repair`, rewrote all 369
   files with consistent types, so nothing had to be re-downloaded. A schema scan afterwards
   found no columns with mixed types.
3. **Regression test:** `test_mixed_types_across_days_still_read` saves one day with whole
   numbers and another with a decimal in the same column, then reads both together.

## What I learned

- Don't let a library infer types per batch when batches are combined later. Declare the
  schema at write time.
- Partitioned data needs checks across partitions, not just within one file. Later idea:
  a nightly check that compares each new file's schema to the expected one and alerts on drift.
- Fix forward and backward: correct the writer, repair what is already stored, and add a test
  so it can't come back.

## Interview version (about 60 seconds)

> While backfilling two seasons of Statcast pitch data into daily Parquet partitions, reads
> across days started failing with a type error. I traced it to schema drift: pandas inferred
> each day's types separately, so a column was saved as integer on days with only whole numbers
> and as a decimal on days with a value like 56.7. Each file was valid, but together they
> couldn't be read. I fixed the writer to declare types explicitly, wrote a one-time repair for
> the 369 files already stored instead of re-downloading them, and added a regression test that
> reproduces the exact failure. The lesson I took into the rest of the pipeline: declare schemas
> at write time, and validate across partitions, not just within one file.
