"""Rules every batch of raw Statcast pitches must pass before we use it."""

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
