#!/usr/bin/env python3
"""View LanceDB data as Pandas DataFrames and CSV files."""

from pathlib import Path

import pandas as pd

from hta_predictor.retrieval.lancedb_store import LanceRetrievalStore

REPO_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = REPO_ROOT / "data" / "lancedb_test"

print(f"\nConverting LanceDB to Pandas DataFrames from {DB_PATH}...\n")

if not DB_PATH.exists():
    raise SystemExit(f"Database path not found: {DB_PATH}")

store = LanceRetrievalStore(str(DB_PATH))
available = set(store._tables)
print(f"Available tables: {sorted(available)}")


def load_rows(table_name: str):
    if table_name not in available:
        print(f"Skipping missing table: {table_name}")
        return None
    return store.table_rows(table_name)


# ============ CASES ============
cases_rows = load_rows("appraisal_cases")
if cases_rows is not None:
    print("1. Loading appraisal_cases as DataFrame...")
    cases_df = pd.DataFrame(cases_rows)
    print(f"   Shape: {cases_df.shape}")
    print(f"\n{cases_df[['case_id', 'asset_name', 'mechanism', 'source_quality']]}")

    out_path = REPO_ROOT / "lancedb_appraisal_cases.csv"
    cases_df.to_csv(out_path, index=False)
    print(f"\n   ✅ Saved to: {out_path}")
else:
    print("1. Skipping appraisal_cases because the table is unavailable.\n")


# ============ PASSAGES ============
passages_rows = load_rows("evidence_chunks")
if passages_rows is not None:
    print("\n2. Loading evidence_chunks sample as DataFrame...")
    passages_full = pd.DataFrame(passages_rows)
    passages_df = passages_full[["chunk_id", "case_id", "page_start", "text", "confidence"]].head(20)

    print(f"   Total: {len(passages_full)} passages")
    print(f"   Showing: {len(passages_df)} passages\n")
    print(passages_df)

    all_path = REPO_ROOT / "lancedb_evidence_chunks_all.csv"
    sample_path = REPO_ROOT / "lancedb_evidence_chunks_sample_20.csv"
    passages_full.to_csv(all_path, index=False)
    print(f"\n   ✅ Saved all to: {all_path}")
    passages_df.to_csv(sample_path, index=False)
    print(f"   ✅ Saved sample to: {sample_path}")
else:
    print("\n2. Skipping evidence_chunks because the table is unavailable.\n")

print("\nYou can now open the CSV files in Excel!")
