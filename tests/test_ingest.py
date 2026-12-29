import duckdb
import pandas as pd

from pitchline.ingest.load import load
from pitchline.ingest.statcast import save


def fake_pitches() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_date": ["2025-04-01", "2025-04-01", "2025-04-02"],
            "pitcher": [1, 1, 2],
            "pitch_type": ["FF", "SL", "FF"],
            "release_speed": [95.1, 86.4, 93.0],
        }
    )


def test_save_writes_one_folder_per_date(tmp_path):
    paths = save(fake_pitches(), raw_dir=tmp_path)
    folders = sorted(p.parent.name for p in paths)
    assert folders == ["game_date=2025-04-01", "game_date=2025-04-02"]


def test_load_reads_every_pitch(tmp_path):
    save(fake_pitches(), raw_dir=tmp_path / "raw")
    n = load(raw_dir=tmp_path / "raw", db_path=tmp_path / "test.duckdb")
    assert n == 3
    con = duckdb.connect(str(tmp_path / "test.duckdb"))
    dates = con.execute(
        "SELECT DISTINCT CAST(game_date AS VARCHAR) FROM pitches ORDER BY 1"
    ).fetchall()
    assert dates == [("2025-04-01",), ("2025-04-02",)]


def test_fetch_keeps_regular_season_only(monkeypatch):
    import pybaseball

    df = fake_pitches().assign(game_type=["S", "R", "R"])
    monkeypatch.setattr(pybaseball, "statcast", lambda start_dt, end_dt: df)
    monkeypatch.setattr(pybaseball.cache, "enable", lambda: None)
    from pitchline.ingest.statcast import fetch

    assert list(fetch("2025-03-20", "2025-04-02")["game_type"]) == ["R", "R"]


def test_mixed_types_across_days_still_read(tmp_path):
    day1 = fake_pitches().iloc[:2].assign(bat_speed=[70, 71])
    day2 = fake_pitches().iloc[2:].assign(bat_speed=[56.7])
    save(day1, raw_dir=tmp_path)
    save(day2, raw_dir=tmp_path)
    df = pd.read_parquet(tmp_path)
    assert sorted(df["bat_speed"]) == [56.7, 70.0, 71.0]
