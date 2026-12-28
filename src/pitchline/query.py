"""Run a .sql file against the Pitchline database and print the result."""

import sys
from pathlib import Path

import duckdb

con = duckdb.connect("data/pitchline.duckdb", read_only=True)
sql = Path(sys.argv[1]).read_text()
print(con.execute(sql).df().to_string(max_rows=40))
