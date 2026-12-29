"""Load the raw Parquet files into a DuckDB database you can query with SQL."""

from pathlib import Path

import duckdb

DB_PATH = Path("data/pitchline.duckdb")


def load(raw_dir: Path = Path("data/raw/statcast"), db_path: Path = DB_PATH) -> int:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute(
        """
        CREATE OR REPLACE TABLE pitches AS
        SELECT * FROM read_parquet(?, hive_partitioning = true)
        """,
        [str(raw_dir / "*" / "*.parquet")],
    )
    row = con.execute("SELECT count(*) FROM pitches").fetchone()
    con.close()
    if row is None:
        raise RuntimeError("count query returned nothing")
    return int(row[0])


if __name__ == "__main__":
    print(f"pitches table now has {load():,} rows")
