from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import os as _os
ROOT = Path(_os.environ.get("ECG_ROOT", Path(__file__).resolve().parents[2]))
DS_DIR = ROOT / _os.environ.get("ECG_ANALYSIS_ROOT", "<ANALYSIS_ROOT>") \
              / _os.environ.get("ECG_DATASET_NAME", "<DATASET_NAME>")

SPLITS = ("train", "valid", "test", "external_test")
N_SPLITS = 10
TRAIN_FOLDS = set(range(0, 7))
VALID_FOLDS = {7}
TEST_FOLDS  = {8, 9}


def normalize_patient_key(name) -> str | None:
    if name is None:
        return None
    s = str(name)
    if s.strip() == "" or s.strip().lower() in ("nan", "none", "<na>", "null"):
        return None
    s = unicodedata.normalize("NFKC", s)
    s = s.casefold()
    s = re.sub(r"[^\w]", "", s, flags=re.UNICODE)
    return s or None


def assign_splits(meta: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    df = meta.copy()
    df["split"] = pd.Series(pd.NA, index=df.index, dtype="object")

    if "patient_key" not in df.columns:
        raise ValueError("metadata missing patient_key column; cannot group split")

    df["_group_key"] = df["patient_key"].map(normalize_patient_key)

    tj_mask = df["original_filename"].astype(str).str.startswith("<EXT_PREFIX>")
    df.loc[tj_mask, "split"] = "external_test"

    int_keys = set(df.loc[~tj_mask, "_group_key"].dropna())
    ext_keys = set(df.loc[tj_mask, "_group_key"].dropna())
    cross = sorted(map(str, int_keys & ext_keys))
    if cross:
        preview = ", ".join(cross[:20]) + (" ..." if len(cross) > 20 else "")
        raise ValueError(
            f"{len(cross)} normalized patient key(s) appear in both the internal "
            f"cohort and external_test: {preview}\n"
            "Investigate with 12_audit_patient_identity.py and correct the source "
            "identity fields before regenerating splits."
        )

    zs = df[~tj_mask].copy()
    if zs["_group_key"].isna().any():
        n_null = int(zs["_group_key"].isna().sum())
        raise ValueError(f"{n_null} internal records have null/blank patient key - cannot split safely")

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    fold = np.full(len(zs), -1, dtype=int)
    for fold_idx, (_, te_idx) in enumerate(
        sgkf.split(np.arange(len(zs)), zs["label"].astype(int), zs["_group_key"].astype(str))
    ):
        fold[te_idx] = fold_idx
    assert (fold >= 0).all(), "some zs rows missed fold assignment"

    fold_to_split = {**{i: "train" for i in TRAIN_FOLDS},
                     **{i: "valid" for i in VALID_FOLDS},
                     **{i: "test"  for i in TEST_FOLDS}}
    zs_split = pd.Series(fold).map(fold_to_split).values
    df.loc[~tj_mask, "split"] = zs_split

    return df.drop(columns=["_group_key"])


def print_summary(df: pd.DataFrame) -> None:
    print("\n=== Split summary ===")
    print(f"total rows: {len(df)}")
    for s in SPLITS:
        sub = df[df["split"] == s]
        n = len(sub)
        if n == 0:
            print(f"  {s:14s}  0 rows")
            continue
        n_patients = int(sub["patient_key"].dropna().nunique())
        cb_pos = int((sub["label"] == 1).sum())
        omi_pos = int((sub["omi_label"] == 1).sum())
        print(f"  {s:14s}  n={n:>5}  patients={n_patients:>5}  "
              f"CB+={cb_pos:>5} ({100*cb_pos/n:5.2f}%)  "
              f"OMI+={omi_pos:>5} ({100*omi_pos/n:5.2f}%)")

    zs = df[~df["original_filename"].astype(str).str.startswith("<EXT_PREFIX>")]
    if len(zs) > 0:
        overall_cb = (zs["label"] == 1).mean() * 100
        overall_omi = (zs["omi_label"] == 1).mean() * 100
        print(f"\nzs overall CB+:  {overall_cb:.2f}%   OMI+: {overall_omi:.2f}%")

    print("\nPatient overlap check (normalized name; must be 0):")
    norm = df["patient_key"].map(normalize_patient_key)
    sets = {s: set(norm[df["split"] == s].dropna())
            for s in ("train", "valid", "test", "external_test")}
    for a, b in [("train", "valid"), ("train", "test"), ("valid", "test"),
                 ("train", "external_test"), ("valid", "external_test"),
                 ("test", "external_test")]:
        overlap = len(sets[a] & sets[b])
        flag = "" if overlap == 0 else "  <-- PATIENT OVERLAP"
        print(f"  {a} & {b} = {overlap}{flag}")


def _max_cb_deviation(df: pd.DataFrame) -> float:
    zs = df[~df["original_filename"].astype(str).str.startswith("<EXT_PREFIX>")]
    overall = (zs["label"] == 1).mean() * 100
    dev = 0.0
    for s in ("train", "valid", "test"):
        sub = zs[zs["split"] == s]
        pct = (sub["label"] == 1).mean() * 100
        dev = max(dev, abs(pct - overall))
    return dev


def search_seed(meta: pd.DataFrame, candidates: range,
                target_tol_pp: float = 2.0) -> tuple[int, float, pd.DataFrame]:
    best = (None, float("inf"), None)
    print(f"Searching {len(candidates)} seeds for best CB balance (tol {target_tol_pp}pp)...")
    for s in candidates:
        df = assign_splits(meta, seed=s)
        dev = _max_cb_deviation(df)
        if dev < best[1]:
            best = (s, dev, df)
        if dev <= target_tol_pp:
            print(f"  seed {s:4d} -> max_dev={dev:.2f}pp OK (within tol)")
            return best
    print(f"  best after search: seed={best[0]}  max_dev={best[1]:.2f}pp "
          f"({'within' if best[1] <= target_tol_pp else 'EXCEEDS'} tol {target_tol_pp}pp)")
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--search-budget", type=int, default=200)
    ap.add_argument("--tol-pp", type=float, default=2.0)
    args = ap.parse_args()

    src = DS_DIR / "metadata_with_omi_qc_visits.parquet"
    if not src.exists():
        sys.exit(f"missing canonical metadata at {src}")
    meta = pd.read_parquet(src)
    print(f"Loaded {len(meta)} rows from {src.name}")

    if not args.search:
        df = assign_splits(meta, seed=args.seed)
        seed_used = args.seed
    else:
        seed_used, best_dev, df = search_seed(
            meta, range(args.search_budget), args.tol_pp)
        print(f"Selected seed = {seed_used} (max CB deviation = {best_dev:.2f}pp)")

    dst = DS_DIR / "metadata_final.parquet"
    df.to_parquet(dst, index=False)
    print(f"Wrote {dst} (cols={len(df.columns)})")

    for s in SPLITS:
        sub = df[df["split"] == s]
        out = DS_DIR / f"split_{s}.parquet"
        sub.to_parquet(out, index=False)
        print(f"  + {out.name}  n={len(sub)}")

    print_summary(df)


if __name__ == "__main__":
    main()
