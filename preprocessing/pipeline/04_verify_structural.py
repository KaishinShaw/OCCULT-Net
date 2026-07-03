from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pipeline_utils import du, dataset_names

DATASETS = dataset_names(["<DATASET_NAME>", "<COHORT_EXT>", "<COHORT_INT>"])
EXPECTED_N = {}
HAS_DEMO   = {"<DATASET_NAME>": True, "<COHORT_EXT>": False, "<COHORT_INT>": False}

SAMPLE_N = 200


def collect_one(ds_dir: Path) -> dict:
    name = ds_dir.name
    raw = ds_dir / "raw"
    expected = EXPECTED_N.get(name)
    has_demo = HAS_DEMO.get(name, False)

    cb  = pd.read_csv(raw / "CB_label.csv")
    omi = pd.read_csv(raw / "OMI_label.csv")
    meta = pd.read_parquet(ds_dir / "metadata.parquet")
    meta_omi = pd.read_parquet(ds_dir / "metadata_with_omi.parquet")
    if expected is None:
        expected = len(meta_omi)
    counts = {
        "raw_dat":          sum(1 for _ in (raw / "dat_files").glob("*.dat")),
        "cb_csv_rows":      len(cb),
        "omi_csv_rows":     len(omi),
        "metadata_rows":    len(meta),
        "metadata_omi_rows": len(meta_omi),
        "signal_npy":       sum(1 for _ in (ds_dir / "signal").glob("*.npy")),
        "images_clean":     sum(1 for _ in (ds_dir / "images_clean").glob("*.png")),
        "images_with_leads": sum(1 for _ in (ds_dir / "images_with_leads").glob("*.png")),
        "images_full":      sum(1 for _ in (ds_dir / "images_full").glob("*.png")),
    }
    counts_pass = all(v == expected for v in counts.values())

    cb_dist  = meta_omi["label"].value_counts().sort_index().to_dict()
    omi_dist = meta_omi["omi_label"].dropna().astype(int).value_counts().sort_index().to_dict()
    omi_missing = int(meta_omi["omi_label"].isna().sum())
    joint = pd.crosstab(meta_omi["label"], meta_omi["omi_label"], dropna=False,
                        rownames=["CB"], colnames=["OMI"])

    demo = None
    if has_demo:
        age = meta_omi["age"].dropna()
        gender_dist = meta_omi["gender"].value_counts(dropna=False).to_dict()
        demo = {
            "age_count":   len(age),
            "age_missing": int(meta_omi["age"].isna().sum()),
            "age_mean":    float(age.mean()) if len(age) else None,
            "age_median":  float(age.median()) if len(age) else None,
            "age_min":     float(age.min()) if len(age) else None,
            "age_max":     float(age.max()) if len(age) else None,
            "gender_dist": gender_dist,
        }

    schema = list(zip(meta_omi.columns, [str(t) for t in meta_omi.dtypes]))

    k = min(SAMPLE_N, len(meta_omi))
    sample = meta_omi.sample(n=k, random_state=42)
    miss_signal = sum(1 for p in sample["signal_path"] if not Path(p).is_file())
    miss_imgs = {col: sum(1 for p in sample[col] if not Path(p).is_file())
                 for col in ["image_clean_path", "image_with_leads_path", "image_full_path"]}
    sample_pass = (miss_signal == 0) and all(v == 0 for v in miss_imgs.values())

    uniq_pass = bool(meta_omi["original_filename"].is_unique and meta_omi["ecg_id"].is_unique)

    csv_cb_dist = cb["CompletelyBlocked"].astype(int).value_counts().sort_index().to_dict()
    csv_omi_dist = omi["OMI"].astype(int).value_counts().sort_index().to_dict()
    cb_match  = (cb_dist == csv_cb_dist)
    omi_match = (omi_dist == csv_omi_dist) and (omi_missing == 0)

    overall_pass = counts_pass and sample_pass and uniq_pass and cb_match and omi_match

    return {
        "name": name,
        "expected": expected,
        "has_demo": has_demo,
        "counts": counts,
        "counts_pass": counts_pass,
        "cb_dist": cb_dist,
        "omi_dist": omi_dist,
        "omi_missing": omi_missing,
        "joint": joint,
        "demo": demo,
        "schema": schema,
        "miss_signal_in_sample": miss_signal,
        "miss_imgs_in_sample": miss_imgs,
        "sample_n": k,
        "sample_pass": sample_pass,
        "uniq_pass": uniq_pass,
        "cb_match_csv": cb_match,
        "omi_match_csv": omi_match,
        "overall_pass": overall_pass,
        "disk": du(ds_dir),
    }


def render_one(rep: dict, out_dir: Path) -> None:
    n = rep["expected"]
    rows = [{"item": k, "count": v, "expected": n, "status": ("PASS" if v == n else "FAIL")}
            for k, v in rep["counts"].items()]
    pd.DataFrame(rows).to_csv(out_dir / "verify_report.csv", index=False)
    print(f"[{rep['name']}] verify_report.csv written "
          f"(overall {'PASS' if rep['overall_pass'] else 'FAIL'})")


def render_summary(root: Path) -> None:
    reps = {ds: collect_one(root / ds) for ds in DATASETS}
    for ds, rep in reps.items():
        render_one(rep, root / ds)
    inv_ok = (
        reps["<COHORT_EXT>"]["counts"]["raw_dat"] + reps["<COHORT_INT>"]["counts"]["raw_dat"]
        == reps["<DATASET_NAME>"]["counts"]["raw_dat"]
        and reps["<COHORT_EXT>"]["counts"]["signal_npy"] + reps["<COHORT_INT>"]["counts"]["signal_npy"]
        == reps["<DATASET_NAME>"]["counts"]["signal_npy"]
    )
    overall = all(r["overall_pass"] for r in reps.values()) and inv_ok
    print(f"cross-dataset structural verification: {'ALL PASS' if overall else 'SOME FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data-dir")
    g.add_argument("--summary")
    args = ap.parse_args()

    if args.data_dir:
        D = Path(args.data_dir).resolve()
        rep = collect_one(D)
        render_one(rep, D)
    else:
        render_summary(Path(args.summary).resolve())


if __name__ == "__main__":
    main()
