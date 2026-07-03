from __future__ import annotations

import argparse
import hashlib
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pipeline_utils import du, dataset_names

DATASETS = dataset_names(["<DATASET_NAME>", "<COHORT_EXT>", "<COHORT_INT>"])
EXPECTED_N = {}
BASELINE_TOL = 1e-6
CRITICAL_COLS = (
    "label", "omi_label", "original_filename", "ecg_id",
    "signal_path", "image_clean_path", "image_with_leads_path", "image_full_path",
)


def _sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _signal_stats(p: str) -> tuple[str, float, float, list[float], list[float]]:
    a = np.load(p)
    mn  = a.mean(axis=1)
    med = np.median(a, axis=1)
    return (Path(p).stem, float(np.abs(med).max()), float(np.abs(mn).max()),
            mn.astype(float).tolist(), med.astype(float).tolist())


def parallel_hashes(paths: list[Path], workers: int = 8) -> dict[str, str]:
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_sha256, str(p)): p.stem for p in paths}
        for f in as_completed(futs):
            out[futs[f]] = f.result()
    return out


def parallel_signal_stats(paths: list[Path], workers: int = 8) -> list:
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_signal_stats, str(p)) for p in paths]
        for f in as_completed(futs):
            out.append(f.result())
    out.sort(key=lambda r: r[0])
    return out


def collect_quality(ds_dir: Path) -> dict:
    name = ds_dir.name
    raw  = ds_dir / "raw"
    cb_csv = pd.read_csv(raw / "CB_label.csv")
    omi_csv = pd.read_csv(raw / "OMI_label.csv")
    meta = pd.read_parquet(ds_dir / "metadata_with_omi.parquet")
    expected = EXPECTED_N.get(name, len(meta))

    cb_nulls   = {c: int(cb_csv[c].isna().sum())  for c in cb_csv.columns}
    omi_nulls  = {c: int(omi_csv[c].isna().sum()) for c in omi_csv.columns}
    meta_nulls = {c: int(meta[c].isna().sum())    for c in meta.columns}
    critical_missing = {c: meta_nulls[c] for c in CRITICAL_COLS if meta_nulls.get(c, 0) > 0}
    missing_pass = (len(critical_missing) == 0)

    miss_signal = sum(1 for p in meta["signal_path"] if not Path(p).is_file())
    miss_imgs = {
        c: sum(1 for p in meta[c] if not Path(p).is_file())
        for c in ("image_clean_path", "image_with_leads_path", "image_full_path")
    }
    disk_pass = (miss_signal == 0) and all(v == 0 for v in miss_imgs.values())

    cb_fn_dups  = int(cb_csv["Filename"].duplicated().sum())
    omi_fn_dups = int(omi_csv["Filename"].duplicated().sum())
    mrn_dups = int(meta["mrn"].duplicated().sum())
    mrn_unique = int(meta["mrn"].nunique())
    name_dups = int(cb_csv["name"].duplicated().sum()) if "name" in cb_csv.columns else 0
    name_unique = int(cb_csv["name"].nunique()) if "name" in cb_csv.columns else 0

    print(f"[{name}] hashing {expected} .dat files...", flush=True)
    dat_paths = sorted((raw / "dat_files").glob("*.dat"))
    dat_hashes = parallel_hashes(dat_paths, workers=8)
    dup_dat_pairs = []
    inv = defaultdict(list)
    for stem, h in dat_hashes.items():
        inv[h].append(stem)
    for h, stems in inv.items():
        if len(stems) > 1:
            dup_dat_pairs.append(stems)
    print(f"[{name}] hashing {expected} .npy files...", flush=True)
    npy_paths = sorted((ds_dir / "signal").glob("*.npy"))
    npy_hashes = parallel_hashes(npy_paths, workers=8)
    dup_npy_pairs = []
    inv = defaultdict(list)
    for stem, h in npy_hashes.items():
        inv[h].append(stem)
    for h, stems in inv.items():
        if len(stems) > 1:
            dup_npy_pairs.append(stems)
    dup_pass = (cb_fn_dups == 0 and omi_fn_dups == 0
                and len(dup_dat_pairs) == 0 and len(dup_npy_pairs) == 0)

    print(f"[{name}] computing baseline stats on {expected} signals...", flush=True)
    sig_rows = parallel_signal_stats(npy_paths, workers=8)
    all_abs_med  = np.array([r[1] for r in sig_rows])
    all_abs_mean = np.array([r[2] for r in sig_rows])
    max_abs_med  = float(all_abs_med.max())
    baseline_pass = max_abs_med < BASELINE_TOL

    mean_matrix = np.array([r[3] for r in sig_rows])
    med_matrix  = np.array([r[4] for r in sig_rows])
    per_lead_mean_mean = mean_matrix.mean(axis=0)
    per_lead_mean_std  = mean_matrix.std(axis=0)
    per_lead_med_max   = np.abs(med_matrix).max(axis=0)

    order = np.argsort(-all_abs_mean)
    top10_mean = [(sig_rows[i][0], float(all_abs_mean[i])) for i in order[:10]]

    stats_rows = []
    fn_map = dict(zip(meta["ecg_id"], meta["original_filename"]))
    for stem, mam, mean_abs, mn, med in sig_rows:
        row = {
            "ecg_id": stem,
            "original_filename": fn_map.get(stem, ""),
            "max_abs_median": mam,
            "max_abs_mean":   mean_abs,
        }
        for i, v in enumerate(mn):
            row[f"mean_lead_{i:02d}"] = v
        for i, v in enumerate(med):
            row[f"median_lead_{i:02d}"] = v
        stats_rows.append(row)
    pd.DataFrame(stats_rows).to_csv(ds_dir / "quality_signal_stats.csv", index=False)

    overall_pass = missing_pass and disk_pass and dup_pass and baseline_pass

    return {
        "name": name, "expected": expected,
        "cb_nulls": cb_nulls, "omi_nulls": omi_nulls, "meta_nulls": meta_nulls,
        "critical_missing": critical_missing, "missing_pass": missing_pass,
        "miss_signal": miss_signal, "miss_imgs": miss_imgs, "disk_pass": disk_pass,
        "cb_fn_dups": cb_fn_dups, "omi_fn_dups": omi_fn_dups,
        "mrn_dups": mrn_dups, "mrn_unique": mrn_unique,
        "name_dups": name_dups, "name_unique": name_unique,
        "dup_dat_pairs": dup_dat_pairs, "dup_npy_pairs": dup_npy_pairs,
        "dup_pass": dup_pass,
        "max_abs_med": max_abs_med, "baseline_pass": baseline_pass,
        "per_lead_mean_mean": per_lead_mean_mean.tolist(),
        "per_lead_mean_std":  per_lead_mean_std.tolist(),
        "per_lead_med_max":   per_lead_med_max.tolist(),
        "top10_mean": top10_mean,
        "all_abs_mean_stats": {
            "min": float(all_abs_mean.min()), "max": float(all_abs_mean.max()),
            "median": float(np.median(all_abs_mean)),
            "mean":   float(all_abs_mean.mean()),
            "p95":    float(np.percentile(all_abs_mean, 95)),
            "p99":    float(np.percentile(all_abs_mean, 99)),
        },
        "dat_hashes": dat_hashes,
        "overall_pass": overall_pass,
        "disk": du(ds_dir),
    }


def render_one(rep: dict, out_dir: Path) -> None:
    print(f"[{rep['name']}] data quality: {'ALL PASS' if rep['overall_pass'] else 'FAIL'} "
          f"(missing={rep['missing_pass']}, disk={rep['disk_pass']}, dup={rep['dup_pass']}, "
          f"baseline={rep['baseline_pass']}); quality_signal_stats.csv written")


def render_summary(root: Path) -> None:
    reps = {ds: collect_quality(root / ds) for ds in DATASETS}
    for ds, rep in reps.items():
        render_one(rep, root / ds)
    tj_hashes_set = set(reps["<COHORT_EXT>"]["dat_hashes"].values())
    zs_hashes_set = set(reps["<COHORT_INT>"]["dat_hashes"].values())
    disjoint_pass = (len(tj_hashes_set & zs_hashes_set) == 0)
    overall = all(reps[d]["overall_pass"] for d in DATASETS) and disjoint_pass
    print(f"data-quality cross-dataset: {'ALL PASS' if overall else 'SOME FAIL'} "
          f"(ext/int .dat content disjoint={disjoint_pass})")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data-dir")
    g.add_argument("--summary")
    args = ap.parse_args()

    if args.data_dir:
        D = Path(args.data_dir).resolve()
        rep = collect_quality(D)
        render_one(rep, D)
    else:
        render_summary(Path(args.summary).resolve())


if __name__ == "__main__":
    main()
