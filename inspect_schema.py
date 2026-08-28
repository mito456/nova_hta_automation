#!/usr/bin/env python3
"""Inspect LanceDB schema to find problematic columns."""
import lancedb
import json

db = lancedb.connect("data/lancedb_test")
print("Tables:", db.table_names())
print()

# Check appraisal_cases schema
if "appraisal_cases" in db.table_names():
    tbl = db.open_table("appraisal_cases")
    print("=== appraisal_cases ===")
    print("Schema:", tbl.schema)
    print()
    
    # Try to read first few rows
    try:
        rows = tbl.limit(1).to_pylist()
        if rows:
            print("First row keys:", rows[0].keys())
            for key in rows[0].keys():
                val = rows[0][key]
                print(f"  {key}: {type(val).__name__} = {str(val)[:100]}")
    except Exception as e:
        print(f"Error reading rows: {e}")

print()

# Check evidence_chunks schema
if "evidence_chunks" in db.table_names():
    tbl = db.open_table("evidence_chunks")
    print("=== evidence_chunks ===")
    print("Schema:", tbl.schema)
