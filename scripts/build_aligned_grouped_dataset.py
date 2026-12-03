"""
Build a row-aligned 20-class grouped Paterson mastersheet from the aligned
source workbook, fixing the row-misalignment found in
``Mastersheet_Paterson_geology_azimuth_filled_2.xlsx``.

Usage:
    python scripts/build_aligned_grouped_dataset.py
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import build_grouped_rock_type, validate_strat_alignment


def main():
    src_path = PROJECT_ROOT / "data" / "Mastersheet_Paterson_geology_azimuth_filled.xlsx"
    out_path = PROJECT_ROOT / "data" / "Mastersheet_Paterson_geology_grouped_aligned.xlsx"

    df = pd.read_excel(src_path, sheet_name="Common_Only")
    df_out = df.drop(columns=["Rock type"]).copy()
    df_out["ROCK_TYPE"] = build_grouped_rock_type(df)

    # Validate stratigraphic alignment on the generated dataset
    check_df = df_out.rename(columns={"ROCK_TYPE": "Rock type"}).copy()
    check_df["SIMPLE_STRAT"] = check_df["SIMPLE_STRAT"].astype(str).str.strip().str.lower()
    validate_strat_alignment(check_df)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df_out.to_excel(writer, sheet_name="Common_Only", index=False)

    print(f"Saved aligned grouped dataset: {out_path} ({len(df_out)} rows, {df_out['ROCK_TYPE'].nunique()} ROCK_TYPE classes)")
    print("\nROCK_TYPE x SIMPLE_STRAT:")
    print(pd.crosstab(df_out["ROCK_TYPE"], check_df["SIMPLE_STRAT"]).to_string())


if __name__ == "__main__":
    main()
