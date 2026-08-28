#!/usr/bin/env python3
"""Test which column causes the StringArray error - simplified."""
import lancedb

db = lancedb.connect("data/lancedb_test")
tbl = db.open_table("appraisal_cases")

columns = [f.name for f in tbl.schema]
print(f"Total columns: {len(columns)}\n")

for i, col_name in enumerate(columns):
    try:
        tbl.select(col_name).limit(1).to_pylist()
        print(f"{i:2d}. OK: {col_name}")
    except Exception as e:
        err_msg = str(e).split('\n')[0][:80]
        print(f"{i:2d}. FAIL: {col_name} | {err_msg}")
