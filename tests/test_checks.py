import pandas as pd
import pandera.errors
import pytest

from pitchline.ingest.checks import validate

FIXTURE = "tests/fixtures/pitches_20.csv"


def test_good_pitches_pass():
    validate(pd.read_csv(FIXTURE))


@pytest.mark.parametrize("speed", [140.0, 12.0])
def test_impossible_velocity_fails(speed):
    df = pd.read_csv(FIXTURE)
    df.loc[0, "release_speed"] = speed
    with pytest.raises(pandera.errors.SchemaErrors):
        validate(df)


def test_duplicate_pitch_fails():
    df = pd.read_csv(FIXTURE)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(pandera.errors.SchemaErrors):
        validate(df)
