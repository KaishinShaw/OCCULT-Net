from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pipeline_utils import du, dataset_names

DATASETS = dataset_names(["<DATASET_NAME>", "<COHORT_EXT>", "<COHORT_INT>"])


RE_TJ_DT = re.compile(r"\.(\d{6})\.(\d{6})")
RE_ZS_DT = re.compile(r"_(\d{4}-\d{2}-\d{2})(\d{6})")


def parse_recording_datetime(orig_filename: str) -> datetime | None:
    s = orig_filename
    if s.startswith(("<EXT_PREFIX>", "<INT_PREFIX>")):
        s = s[4:]
    m = RE_TJ_DT.search(s)
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%y%m%d%H%M%S")
        except ValueError:
            return None
    m = RE_ZS_DT.search(s)
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%Y-%m-%d%H%M%S")
        except ValueError:
            return None
    return None


def _sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parallel_dat_hashes(ds_dir: Path, workers: int = 8) -> dict[str, str]:
    paths = sorted((ds_dir / "raw" / "dat_files").glob("*.dat"))
    print(f"[{ds_dir.name}] hashing {len(paths)} .dat files...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_sha256, [str(p) for p in paths], chunksize=64))
    return {p.stem: h for p, h in zip(paths, results)}


def collect(ds_dir: Path, workers: int = 8) -> dict:
    name = ds_dir.name

    meta_qc_path = ds_dir / "metadata_with_omi_qc.parquet"
    if meta_qc_path.exists():
        meta = pd.read_parquet(meta_qc_path)
    else:
        meta = pd.read_parquet(ds_dir / "metadata_with_omi.parquet")
        cb_csv = pd.read_csv(ds_dir / "raw" / "CB_label.csv")
        if "name" in cb_csv.columns:
            lookup = dict(zip(cb_csv["Filename"].astype(str), cb_csv["name"].astype(str)))
            meta["patient_key"] = meta["original_filename"].astype(str).map(lookup)
        else:
            meta["patient_key"] = None

    n = len(meta)

    meta["recording_datetime"] = meta["original_filename"].astype(str).apply(parse_recording_datetime)
    n_dt_parsed = int(meta["recording_datetime"].notna().sum())

    dat_hashes = parallel_dat_hashes(ds_dir, workers=workers)
    def _stem(of: str) -> str:
        s = of.strip()
        if s.endswith(".dat"):
            s = s[:-4]
        return s
    meta["_dat_stem"] = meta["original_filename"].astype(str).apply(_stem)
    meta["_dat_sha256"] = meta["_dat_stem"].map(dat_hashes)
    n_hash_unmatched = int(meta["_dat_sha256"].isna().sum())

    has_pk = meta["patient_key"].notna()
    grouped_rows = []
    same_name_same_dt_pairs = []
    same_name_dup_hash_pairs = []
    same_name_distinct_mrn_count = 0

    visit_index_col = pd.Series([pd.NA] * n, index=meta.index, dtype="Int64")
    visits_total_col = pd.Series([pd.NA] * n, index=meta.index, dtype="Int64")
    gap_col = pd.Series([np.nan] * n, index=meta.index, dtype="float64")

    for pk, grp in meta[has_pk].groupby("patient_key", sort=False):
        g = grp.sort_values("recording_datetime",
                            na_position="last", kind="stable")
        v_total = len(g)
        visit_index_col.loc[g.index] = list(range(1, v_total + 1))
        visits_total_col.loc[g.index] = v_total

        if v_total > 1:
            hashes = g["_dat_sha256"].dropna().tolist()
            seen = {}
            for stem, h in zip(g["_dat_stem"], g["_dat_sha256"]):
                if pd.isna(h):
                    continue
                if h in seen:
                    same_name_dup_hash_pairs.append((pk, seen[h], stem, h[:12]))
                seen[h] = stem
            dts = g["recording_datetime"].tolist()
            seen_dt = {}
            for stem, dt in zip(g["_dat_stem"], dts):
                if pd.isna(dt):
                    continue
                if dt in seen_dt:
                    same_name_same_dt_pairs.append((pk, seen_dt[dt], stem, str(dt)))
                seen_dt[dt] = stem
            if g["mrn"].nunique() > 1:
                same_name_distinct_mrn_count += 1
            dt_sorted = g["recording_datetime"].values
            for i in range(1, len(dt_sorted)):
                if pd.notna(dt_sorted[i]) and pd.notna(dt_sorted[i - 1]):
                    gap = (dt_sorted[i] - dt_sorted[i - 1]) / np.timedelta64(1, "D")
                    gap_col.loc[g.index[i]] = float(gap)
        grouped_rows.append({
            "patient_key": pk,
            "n_visits": v_total,
            "first_visit": g["recording_datetime"].min(),
            "last_visit":  g["recording_datetime"].max(),
            "span_days":   (float((g["recording_datetime"].max() - g["recording_datetime"].min()) / pd.Timedelta(days=1))
                            if v_total > 1 and pd.notna(g["recording_datetime"].max()) and pd.notna(g["recording_datetime"].min())
                            else 0.0),
            "n_distinct_mrn": int(g["mrn"].nunique()),
            "cb_pos_count":  int((g["label"] == 1).sum()),
            "omi_pos_count": int((g["omi_label"] == 1).sum()),
        })

    meta["visit_index"]       = visit_index_col
    meta["visits_total"]      = visits_total_col
    meta["gap_days_to_prev"]  = gap_col

    pv_df = pd.DataFrame(grouped_rows)
    n_patients = len(pv_df)
    n_with_repeats = int((pv_df["n_visits"] > 1).sum())

    visit_count_dist = Counter(pv_df["n_visits"].tolist())

    gaps = meta["gap_days_to_prev"].dropna().tolist()
    if gaps:
        gap_stats = {
            "n": len(gaps),
            "median": float(np.median(gaps)),
            "p25": float(np.percentile(gaps, 25)),
            "p75": float(np.percentile(gaps, 75)),
            "min": float(min(gaps)),
            "max": float(max(gaps)),
        }
        buckets = {"0-7d": 0, "7-30d": 0, "30-90d": 0, "90-365d": 0, "365d+": 0}
        for g in gaps:
            if g < 7: buckets["0-7d"] += 1
            elif g < 30: buckets["7-30d"] += 1
            elif g < 90: buckets["30-90d"] += 1
            elif g < 365: buckets["90-365d"] += 1
            else: buckets["365d+"] += 1
    else:
        gap_stats = None
        buckets = {}

    same_day_groups = []
    if has_pk.any():
        meta["_rec_date"] = meta["recording_datetime"].apply(
            lambda d: d.date() if pd.notna(d) else pd.NaT)
        by_name_day = meta[has_pk].groupby(["patient_key", "_rec_date"])
        for (pk, day), grp in by_name_day:
            if len(grp) > 1:
                same_day_groups.append({
                    "patient_key": pk,
                    "date": day,
                    "count": len(grp),
                    "distinct_mrn": grp["mrn"].nunique(),
                    "all_distinct_dat": grp["_dat_sha256"].nunique() == len(grp),
                })

    meta_out = meta.drop(columns=["_dat_stem", "_dat_sha256",
                                  "_rec_date" if "_rec_date" in meta.columns else None],
                         errors="ignore")
    meta_out.to_parquet(ds_dir / "metadata_with_omi_qc_visits.parquet", index=False)
    pv_df.to_csv(ds_dir / "patient_visits.csv", index=False)

    return {
        "name": name,
        "n_records": n,
        "n_patients": n_patients,
        "n_with_repeats": n_with_repeats,
        "n_dt_parsed": n_dt_parsed,
        "n_hash_unmatched": n_hash_unmatched,
        "n_same_name_dup_hash": len(same_name_dup_hash_pairs),
        "n_same_name_same_dt":  len(same_name_same_dt_pairs),
        "n_same_name_distinct_mrn": same_name_distinct_mrn_count,
        "n_same_day_groups": len(same_day_groups),
        "same_day_groups": same_day_groups,
        "visit_count_dist": visit_count_dist,
        "gap_stats": gap_stats,
        "gap_buckets": buckets,
        "top10": pv_df.nlargest(10, "n_visits")[
            ["patient_key", "n_visits", "first_visit", "last_visit", "span_days", "n_distinct_mrn"]
        ].to_dict(orient="records"),
        "pv_df": pv_df,
        "disk": du(ds_dir),
    }


def render_one(rep: dict, out_dir: Path) -> None:
    print(f"[{rep['name']}] patient-visits: {rep['n_records']} records / {rep['n_patients']} patients; "
          f"dup_hash={rep['n_same_name_dup_hash']} same_dt={rep['n_same_name_same_dt']}; parquet + csv written")


def render_summary(root: Path, workers: int = 8) -> None:
    reps = {ds: collect(root / ds, workers=workers) for ds in DATASETS}
    for ds, rep in reps.items():
        render_one(rep, root / ds)

    overall = all(reps[d]["n_same_name_dup_hash"] == 0
                  and reps[d]["n_same_name_same_dt"] == 0
                  and reps[d]["n_dt_parsed"] == reps[d]["n_records"]
                  for d in DATASETS)
    print(f"patient-visit cross-dataset: {'ALL PASS' if overall else 'SOME FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data-dir")
    g.add_argument("--summary")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.data_dir:
        D = Path(args.data_dir).resolve()
        rep = collect(D, workers=args.workers)
        render_one(rep, D)
    else:
        render_summary(Path(args.summary).resolve(), workers=args.workers)


if __name__ == "__main__":
    main()
