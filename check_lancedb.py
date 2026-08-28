#!/usr/bin/env python3
"""Check LanceDB version and available methods."""
import lancedb
print(f"LanceDB version: {lancedb.__version__}")

db = lancedb.connect("data/lancedb_test")
tbl = db.open_table("appraisal_cases")

print(f"\nTable type: {type(tbl)}")
print(f"Available methods: {[m for m in dir(tbl) if not m.startswith('_')][:20]}")

# Try to understand the schema issue by examining one row at a time
print("\n=== Trying different read approaches ===")

try:
    print("1. limit(1).to_pylist():")
    result = tbl.limit(1).to_pylist()
    print(f"   Success! Got {len(result)} rows")
except Exception as e:
    print(f"   FAILED: {str(e)[:100]}")

try:
    print("2. limit(0).to_pylist():")
    result = tbl.limit(0).to_pylist()
    print(f"   Success! Got {len(result)} rows")
except Exception as e:
    print(f"   FAILED: {str(e)[:100]}")

try:
    print("3. count():")
    result = tbl.count_rows()
    print(f"   Success! Table has {result} rows")
except Exception as e:
    print(f"   FAILED: {str(e)[:100]}")
