#!/usr/bin/env python3
"""Try to_arrow() on each column."""
import lancedb
import pyarrow as pa

db = lancedb.connect("data/lancedb_test")
tbl = db.open_table("appraisal_cases")

print("Attempting to_arrow()...")
try:
    arrow_table = tbl.to_arrow()
    print(f"Success! Arrow table has {len(arrow_table.columns)} columns")
    print("Columns:", [arrow_table.column(i).type for i in range(len(arrow_table.columns))])
except Exception as e:
    print(f"FAILED at to_arrow(): {type(e).__name__}")
    print(f"Error: {str(e)[:200]}")
    
    # Try to read without to_arrow
    try:
        print("\nTrying search_table.to_table()...")
        search_tbl = tbl.search().limit(1)
        result = search_tbl.to_table()
        print(f"Success!")
    except Exception as e2:
        print(f"Also failed: {str(e2)[:100]}")
