"""Rules every batch of raw Statcast pitches must pass before we use it."""

from pathlib import Path

import pandas as pd
import pandera.errors
import pandera.pandas as pa

PitchSchema = pa.DataFrameSchema(
    {
        "game_pk": pa.Column(int),
        "at_bat_number": pa.Column(int),
        "pitch_number": pa.Column(int),
        "pitcher": pa.Column(int),
        "release_speed": pa.Column(float, pa.Check.in_range(30, 106), nullable=True),
        "plate_x": pa.Column(float, pa.Check.in_range(-5, 5), nullable=True),
        "plate_z": pa.Column(float, pa.Check.in_range(-3, 8), nullable=True),
    },
    # one row per pitch: the same game, at-bat and pitch number never appear twice
    unique=["game_pk", "at_bat_number", "pitch_number"],
    strict=False,  # Statcast has ~100 more columns; we only police these
    coerce=True,
)


def validate(df):
    """Raise a readable error listing every rule that failed."""
    return PitchSchema.validate(df, lazy=True)


# --- Quarantine: keep good pitches, set bad ones aside ---------------------------

QUARANTINE_DIR = Path("data/quarantine")
MAX_BAD_SHARE = 0.01  # more than 1% bad pitches means something upstream is broken


class BatchRejected(Exception):
    """The whole batch is unusable: nothing from it should be saved."""


def split_good_and_bad(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split pitches into ones that pass every rule and ones that don't.

    The bad pitches get a 'failed_checks' column saying which rules they broke.
    Raises BatchRejected for problems with the batch itself, such as a missing column.
    """
    df = df.reset_index(drop=True)
    try:
        return PitchSchema.validate(df, lazy=True), df.iloc[0:0]
    except pandera.errors.SchemaErrors as err:
        cases = err.failure_cases
        batch_level = cases[cases["index"].isna()]
        if not batch_level.empty:
            problems = "; ".join(
                f"{row.check} ({row.failure_case})" for row in batch_level.itertuples()
            )
            raise BatchRejected(f"batch failed whole-batch checks: {problems}") from err
        cases = cases.assign(
            index=cases["index"].astype(int),
            failed=cases["column"].astype(str) + ": " + cases["check"].astype(str),
        )
        reasons = cases.groupby("index")["failed"].agg(
            lambda s: "; ".join(sorted(set(s)))
        )
        bad = df.loc[reasons.index].copy().assign(failed_checks=reasons)
        good = PitchSchema.validate(df.drop(index=reasons.index), lazy=True)
        return good, bad


def quarantine_bad_pitches(
    df: pd.DataFrame,
    label: str,
    quarantine_dir: Path = QUARANTINE_DIR,
    max_bad_share: float = MAX_BAD_SHARE,
) -> pd.DataFrame:
    """Return the good pitches. Write bad ones to 'quarantine_dir/<label>.csv'.

    Raises BatchRejected if more than 'max_bad_share' of the pitches are bad.
    """
    good, bad = split_good_and_bad(df)
    if bad.empty:
        return good
    share = len(bad) / len(df)
    if share > max_bad_share:
        raise BatchRejected(
            f"{len(bad):,} of {len(df):,} pitches failed checks ({share:.1%}), "
            f"above the {max_bad_share:.0%} limit: nothing saved"
        )
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    path = quarantine_dir / f"{label}.csv"
    bad.to_csv(path, index=False)
    print(f"Quarantined {len(bad):,} of {len(df):,} pitches ({share:.2%}) to {path}")
    return good
