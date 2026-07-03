from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    args = ap.parse_args()

    D = Path(args.data_dir)
    omi_csv = D / "raw" / "OMI_label.csv"
    meta_pq = D / "metadata.parquet"
    out_pq  = D / "metadata_with_omi.parquet"

    omi = pd.read_csv(omi_csv)
    omi.columns = [c.strip().replace("﻿", "") for c in omi.columns]
    omi["Filename"] = omi["Filename"].astype(str).str.strip()
    lookup = dict(zip(omi["Filename"], omi["OMI"].astype(int)))

    df = pd.read_parquet(meta_pq).copy()
    df["original_filename"] = df["original_filename"].astype(str).str.strip()
    df["omi_label"] = df["original_filename"].map(lookup).astype("Int64")
    n_unmatched = int(df["omi_label"].isna().sum())

    df.to_parquet(out_pq, index=False)

    print(f"[{D.name}]")
    print(f"  rows               : {len(df)}")
    print(f"  omi_unmatched      : {n_unmatched}")
    print(f"  CB  dist (label)   : {df['label'].value_counts().to_dict()}")
    print(f"  OMI dist (omi_label): {df['omi_label'].value_counts(dropna=False).to_dict()}")
    print(f"  CB x OMI joint:")
    ct = pd.crosstab(df["label"], df["omi_label"], dropna=False,
                     rownames=["CB"], colnames=["OMI"])
    print(ct)
    print(f"  saved -> {out_pq}")


if __name__ == "__main__":
    main()
