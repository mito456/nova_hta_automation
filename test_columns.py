#!/usr/bin/env python3
"""Test which column causes the StringArray error."""
import lancedb
import pyarrow as pa

db = lancedb.connect("data/lancedb_test")
tbl = db.open_table("appraisal_cases")

# Try to read just the schema
print("Schema:", tbl.schema)
print()

# Try to select each column individually
columns = [f.name for f in tbl.schema]
print(f"Total columns: {len(columns)}")
print()

for col_name in columns:
    try:
        result = tbl.select([col_name]).to_pylist()
        print(f"✓ {col_name}: OK")
    except Exception as e:
        print(f"✗ {col_name}: FAILED - {str(e)[:100]}")
