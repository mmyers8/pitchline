import pandas as pd
import pytest

from pitchline.ingest.checks import BatchRejected, quarantine_bad_pitches

FIXTURE = "tests/fixtures/pitches_20.csv"


def test_clean_batch_quarantines_nothing(tmp_path):
    df = pd.read_csv(FIXTURE)
    good = quarantine_bad_pitches(df, "clean", quarantine_dir=tmp_path)
    assert len(good) == len(df)
    assert list(tmp_path.iterdir()) == []


def test_bad_pitch_is_set_aside_and_the_rest_are_kept(tmp_path):
    df = pd.read_csv(FIXTURE)
    df.loc[3, "release_speed"] = 140.0
    good = quarantine_bad_pitches(
        df, "one_bad", quarantine_dir=tmp_path, max_bad_share=0.10
    )
    assert len(good) == len(df) - 1
    assert 140.0 not in good["release_speed"].tolist()
    bad = pd.read_csv(tmp_path / "one_bad.csv")
    assert bad["release_speed"].tolist() == [140.0]
    assert "release_speed" in bad["failed_checks"].iloc[0]


def test_duplicated_pitch_is_quarantined(tmp_path):
    df = pd.read_csv(FIXTURE)
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    good = quarantine_bad_pitches(
        df, "dupes", quarantine_dir=tmp_path, max_bad_share=0.20
    )
    keys = ["game_pk", "at_bat_number", "pitch_number"]
    assert not good.duplicated(keys).any()
    assert len(pd.read_csv(tmp_path / "dupes.csv")) == 2  # both copies, for review


def test_too_many_bad_pitches_rejects_the_batch(tmp_path):
    df = pd.read_csv(FIXTURE)
    df.loc[3, "release_speed"] = 140.0  # 1 of 20 = 5%, above the default 1% limit
    with pytest.raises(BatchRejected, match="above the 1% limit"):
        quarantine_bad_pitches(df, "too_many", quarantine_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_missing_column_rejects_the_batch(tmp_path):
    df = pd.read_csv(FIXTURE).drop(columns=["pitcher"])
    with pytest.raises(BatchRejected, match="column_in_dataframe"):
        quarantine_bad_pitches(df, "broken", quarantine_dir=tmp_path)


def test_backfill_skips_a_rejected_month_and_keeps_going(monkeypatch, capsys):
    from pitchline.ingest import backfill as bf

    good = pd.read_csv(FIXTURE)
    broken = good.drop(columns=["pitcher"])
    batches = iter([broken] + [good] * 7)  # March is broken, April-October are fine
    saved = []
    monkeypatch.setattr(bf, "fetch", lambda start, end: next(batches))
    monkeypatch.setattr(bf, "save", lambda df: saved.append(len(df)))

    rejected = bf.backfill(2025)

    assert rejected == ["2025-03-01 to 2025-03-31"]
    assert saved == [len(good)] * 7
    assert "REJECTED" in capsys.readouterr().out
