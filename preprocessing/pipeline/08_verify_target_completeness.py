from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pipeline_utils import dataset_names

DATASETS = dataset_names(["<DATASET_NAME>", "<COHORT_EXT>", "<COHORT_INT>"])
EXPECTED_N = {}

META_CANDIDATES = (
    "metadata_with_omi_qc_visits.parquet",
    "metadata_with_omi_qc.parquet",
    "metadata_with_omi.parquet",
)


def _pick_meta(ds_dir: Path) -> Path:
    for name in META_CANDIDATES:
        p = ds_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no metadata_with_omi*.parquet under {ds_dir}")


def collect(ds_dir: Path) -> dict:
    name = ds_dir.name
    expected = EXPECTED_N.get(name)
    raw = ds_dir / "raw"

    meta_path = _pick_meta(ds_dir)
    meta = pd.read_parquet(meta_path)
    cb_csv  = pd.read_csv(raw / "CB_label.csv")
    omi_csv = pd.read_csv(raw / "OMI_label.csv")

    n = len(meta)
    if expected is None:
        expected = n

    cb_null = int(meta["label"].isna().sum())
    cb_pass = (cb_null == 0)

    omi_null = int(meta["omi_label"].isna().sum())
    omi_pass = (omi_null == 0)

    n_cb_csv = len(cb_csv)
    n_omi_csv = len(omi_csv)
    count_pass = (n == expected == n_cb_csv == n_omi_csv)

    meta_fn = set(meta["original_filename"].astype(str))
    cb_fn   = set(cb_csv["Filename"].astype(str))
    omi_fn  = set(omi_csv["Filename"].astype(str))
    diff_meta_cb   = (meta_fn - cb_fn)  | (cb_fn - meta_fn)
    diff_meta_omi  = (meta_fn - omi_fn) | (omi_fn - meta_fn)
    fn_equal_pass = (len(diff_meta_cb) == 0 and len(diff_meta_omi) == 0)

    cb_vals  = set(meta["label"].dropna().astype(int).unique().tolist())
    omi_vals = set(meta["omi_label"].dropna().astype(int).unique().tolist())
    binary_pass = (cb_vals.issubset({0, 1}) and omi_vals.issubset({0, 1}))

    both_mask = meta["label"].notna() & meta["omi_label"].notna()
    n_both = int(both_mask.sum())

    joint = pd.crosstab(meta["label"], meta["omi_label"], dropna=False,
                        rownames=["CB"], colnames=["OMI"])

    overall_pass = cb_pass and omi_pass and count_pass and fn_equal_pass and binary_pass and (n_both == expected)

    return {
        "name": name, "expected": expected, "n": n,
        "cb_null": cb_null,   "cb_pass": cb_pass,
        "omi_null": omi_null, "omi_pass": omi_pass,
        "n_cb_csv": n_cb_csv, "n_omi_csv": n_omi_csv, "count_pass": count_pass,
        "diff_meta_cb_n": len(diff_meta_cb),
        "diff_meta_omi_n": len(diff_meta_omi),
        "fn_equal_pass": fn_equal_pass,
        "cb_vals": cb_vals, "omi_vals": omi_vals, "binary_pass": binary_pass,
        "n_both": n_both,
        "joint": joint,
        "overall_pass": overall_pass,
        "meta_path": str(meta_path),
    }


def render_one(rep: dict, out_dir: Path) -> None:
    status = "PASS" if rep["overall_pass"] else "FAIL"
    print(f"[{rep['name']}] target completeness: {status} "
          f"(both={rep['n_both']}/{rep['n']}, CB_null={rep['cb_null']}, OMI_null={rep['omi_null']})")


def render_summary(root: Path) -> None:
    reps = {ds: collect(root / ds) for ds in DATASETS}
    for ds, rep in reps.items():
        render_one(rep, root / ds)

    overall = all(reps[d]["overall_pass"] for d in DATASETS)
    print(f"target completeness cross-dataset: {'ALL PASS' if overall else 'SOME FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data-dir")
    g.add_argument("--summary")
    args = ap.parse_args()

    if args.data_dir:
        D = Path(args.data_dir).resolve()
        rep = collect(D)
        render_one(rep, D)
    else:
        render_summary(Path(args.summary).resolve())


if __name__ == "__main__":
    main()
