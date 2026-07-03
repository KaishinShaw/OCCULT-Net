from __future__ import annotations

import argparse
import difflib
import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("ECG_ROOT", Path(__file__).resolve().parents[2]))
DS_DIR = ROOT / os.environ.get("ECG_ANALYSIS_ROOT", "<ANALYSIS_ROOT>") \
              / os.environ.get("ECG_DATASET_NAME", "<DATASET_NAME>")
SPLITS = ("train", "valid", "test", "external_test")
INTERNAL = ("train", "valid", "test")


def _load_normalizer():
    path = Path(__file__).resolve().parent / "09_split_dataset.py"
    spec = importlib.util.spec_from_file_location("_split_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.normalize_patient_key


def _load_splits() -> dict[str, pd.DataFrame]:
    frames = {}
    if all((DS_DIR / f"split_{s}.parquet").exists() for s in SPLITS):
        for s in SPLITS:
            frames[s] = pd.read_parquet(DS_DIR / f"split_{s}.parquet")
        return frames
    final = DS_DIR / "metadata_final.parquet"
    if final.exists():
        df = pd.read_parquet(final)
        for s in SPLITS:
            frames[s] = df[df["split"] == s].copy()
        return frames
    sys.exit(f"no split artifacts under {DS_DIR}; run 09_split_dataset.py first")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--near-dups", action="store_true")
    ap.add_argument("--cutoff", type=float, default=0.90)
    args = ap.parse_args()

    normalize = _load_normalizer()
    frames = _load_splits()

    key_sets: dict[str, set] = {}
    print("=== 1. Records vs distinct patients (normalized name) ===")
    for s in SPLITS:
        df = frames[s]
        keys = df["patient_key"].map(normalize).dropna()
        key_sets[s] = set(keys)
        n_null = int(df["patient_key"].map(normalize).isna().sum())
        print(f"  {s:14s}  n_ECG={len(df):>5}  n_patients={len(key_sets[s]):>5}  "
              f"ECG/patient={len(df)/max(len(key_sets[s]),1):.2f}"
              + (f"  (null key: {n_null})" if n_null else ""))

    hard_overlap_failure = False

    print("\n=== 2. Internal split overlaps (must be 0) ===")
    for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
        inter = key_sets[a] & key_sets[b]
        print(f"  {a} & {b} = {len(inter)}"
              + ("" if not inter else f"  <-- PATIENT OVERLAP: {sorted(inter)[:10]}"))
        hard_overlap_failure = hard_overlap_failure or bool(inter)

    print("\n=== 3. Internal & external_test (cross-cohort overlap) ===")
    internal_keys = set().union(*(key_sets[s] for s in INTERNAL))
    cross = internal_keys & key_sets["external_test"]
    print(f"  internal & external_test = {len(cross)}"
          + ("" if not cross else f"  <-- PATIENT OVERLAP: {sorted(cross)[:20]}"))
    hard_overlap_failure = hard_overlap_failure or bool(cross)

    if args.near_dups:
        print(f"\n=== 4. Fuzzy internal<->external name matches (cutoff={args.cutoff}) ===")
        ext_list = sorted(key_sets["external_test"])
        hits = 0
        for k in sorted(internal_keys):
            close = difflib.get_close_matches(k, ext_list, n=1, cutoff=args.cutoff)
            if close and close[0] != k:
                print(f"  internal '{k}'  ~  external '{close[0]}'")
                hits += 1
        print(f"  {hits} near-duplicate pair(s) flagged for manual review "
              f"(similar name != same patient; verify).")

    print("\n=== Verdict ===")
    if hard_overlap_failure:
        print("  FAIL: patient identity overlaps found - investigate before trusting metrics.")
        sys.exit(1)
    print("  PASS: no exact normalized-name overlap across splits/cohorts.")


if __name__ == "__main__":
    main()
