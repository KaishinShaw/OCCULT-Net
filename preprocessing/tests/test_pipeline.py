from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import os as _os
PROJ_ROOT = Path(_os.environ.get("ECG_ROOT", Path(__file__).resolve().parents[2]))
TAR_PATH  = Path("<SOURCE_ARCHIVE>")
FA_DIR    = PROJ_ROOT / "<ANALYSIS_ROOT>"

DATASETS: list[dict[str, Any]] = [
    {
        "name":             "<DATASET_NAME>",
        "n":                None,
        "tar_subdir":       "<MERGED_DIR>",
        "has_demographics": True,
        "filename_prefix":  ("<EXT_PREFIX>", "<INT_PREFIX>"),
    },
    {
        "name":             "<COHORT_EXT>",
        "n":                None,
        "tar_subdir":       "<COHORT_EXT>",
        "has_demographics": False,
        "filename_prefix":  None,
    },
    {
        "name":             "<COHORT_INT>",
        "n":                None,
        "tar_subdir":       "<COHORT_INT>",
        "has_demographics": False,
        "filename_prefix":  None,
    },
]
DS_PARAMS = pytest.mark.parametrize("ds", DATASETS, ids=lambda d: d["name"])
LAYER = pytest.mark.layer

SAMPLE_N = 50


def ds_dir(ds: dict[str, Any]) -> Path:
    return FA_DIR / ds["name"]


def raw_dir(ds: dict[str, Any]) -> Path:
    return ds_dir(ds) / "raw"


def _tar_list(prefix: str) -> list[str]:
    out = subprocess.run(
        ["tar", "-tzf", str(TAR_PATH)],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    return [ln for ln in out if ln.startswith(prefix)]


def load_metadata(ds: dict[str, Any]) -> pd.DataFrame:
    return pd.read_parquet(ds_dir(ds) / "metadata.parquet")


def load_metadata_with_omi(ds: dict[str, Any]) -> pd.DataFrame:
    return pd.read_parquet(ds_dir(ds) / "metadata_with_omi.parquet")


def load_cb_csv(ds: dict[str, Any]) -> pd.DataFrame:
    return pd.read_csv(raw_dir(ds) / "CB_label.csv")


def load_omi_csv(ds: dict[str, Any]) -> pd.DataFrame:
    return pd.read_csv(raw_dir(ds) / "OMI_label.csv")


def pytest_configure(config):
    config.addinivalue_line("markers", "layer(n): TDD layer (1..5)")


@pytest.mark.layer(1)
def test_source_tar_exists():
    assert TAR_PATH.exists(), f"missing {TAR_PATH}"
    sz_mb = TAR_PATH.stat().st_size / 1024 / 1024
    assert 400 < sz_mb < 600, f"unexpected size {sz_mb:.1f} MB"


@pytest.mark.layer(1)
@DS_PARAMS
def test_source_tar_contains_subset(ds):
    entries = _tar_list(f"{ds['tar_subdir']}/dat_files/")
    dat_entries = [e for e in entries if e.endswith(".dat")]
    assert ds["n"] is None or len(dat_entries) == ds["n"], (
        f"{ds['name']}: tar contains {len(dat_entries)} .dat, expected {ds['n']}"
    )


@pytest.mark.layer(1)
@DS_PARAMS
def test_source_csvs_present(ds):
    entries = _tar_list(f"{ds['tar_subdir']}/")
    names = {e.split("/")[-1] for e in entries}
    assert "CB_label.csv" in names, f"{ds['name']}: missing CB_label.csv in tar"
    assert "OMI_label.csv" in names, f"{ds['name']}: missing OMI_label.csv in tar"


@pytest.mark.layer(1)
def test_merged_equals_tj_union_zs():
    tj = {Path(e).name for e in _tar_list("<COHORT_EXT>/dat_files/") if e.endswith(".dat")}
    zs = {Path(e).name for e in _tar_list("<COHORT_INT>/dat_files/") if e.endswith(".dat")}
    mg = {Path(e).name for e in _tar_list("<MERGED_DIR>/dat_files/") if e.endswith(".dat")}
    expected = {f"<EXT_PREFIX>{n}" for n in tj} | {f"<INT_PREFIX>{n}" for n in zs}
    assert tj.isdisjoint(zs), "tj and zs share filenames"
    assert mg == expected, (
        f"merged != tj+<EXT_PREFIX> union zs+<INT_PREFIX>: missing={expected - mg} extra={mg - expected}"
    )


@pytest.mark.layer(2)
@DS_PARAMS
def test_raw_dat_files_count(ds):
    d = raw_dir(ds) / "dat_files"
    assert d.is_dir(), f"missing {d}"
    n = sum(1 for _ in d.glob("*.dat"))
    assert ds["n"] is None or n == ds["n"], f"{ds['name']}: {n} .dat files, expected {ds['n']}"


@pytest.mark.layer(2)
@DS_PARAMS
def test_raw_csvs_exist(ds):
    cb = raw_dir(ds) / "CB_label.csv"
    omi = raw_dir(ds) / "OMI_label.csv"
    assert cb.is_file() and cb.stat().st_size > 0, f"{ds['name']}: missing/empty {cb}"
    assert omi.is_file() and omi.stat().st_size > 0, f"{ds['name']}: missing/empty {omi}"


@pytest.mark.layer(2)
@DS_PARAMS
def test_cb_csv_schema(ds):
    df = load_cb_csv(ds)
    assert ds["n"] is None or len(df) == ds["n"], f"{ds['name']}: CB CSV has {len(df)} rows, expected {ds['n']}"
    cols = set(df.columns)
    required = {"Filename", "name", "CompletelyBlocked"}
    assert required.issubset(cols), f"{ds['name']}: CB missing columns {required - cols}"
    if ds["has_demographics"]:
        demo = {"mrn", "sex", "age"}
        assert demo.issubset(cols), f"{ds['name']}: CB missing demographics {demo - cols}"
    assert set(df["CompletelyBlocked"].dropna().unique()).issubset({0, 1}), \
        f"{ds['name']}: CB label values out of {{0,1}}"


@pytest.mark.layer(2)
@DS_PARAMS
def test_omi_csv_schema(ds):
    df = load_omi_csv(ds)
    assert ds["n"] is None or len(df) == ds["n"], f"{ds['name']}: OMI CSV has {len(df)} rows, expected {ds['n']}"
    cols = set(df.columns)
    required = {"Filename", "name", "OMI"}
    assert required.issubset(cols), f"{ds['name']}: OMI missing columns {required - cols}"
    if ds["has_demographics"]:
        demo = {"mrn", "sex", "age"}
        assert demo.issubset(cols), f"{ds['name']}: OMI missing demographics {demo - cols}"
    assert set(df["OMI"].dropna().unique()).issubset({0, 1}), \
        f"{ds['name']}: OMI label values out of {{0,1}}"


@pytest.mark.layer(2)
@DS_PARAMS
def test_cb_omi_filenames_match(ds):
    cb = set(load_cb_csv(ds)["Filename"].astype(str).str.strip())
    omi = set(load_omi_csv(ds)["Filename"].astype(str).str.strip())
    assert cb == omi, f"{ds['name']}: CB and OMI Filename sets differ "\
                      f"(CB-OMI={len(cb-omi)}, OMI-CB={len(omi-cb)})"
    assert ds["n"] is None or len(cb) == ds["n"], f"{ds['name']}: unique Filenames {len(cb)} != {ds['n']}"


@pytest.mark.layer(3)
@DS_PARAMS
def test_signal_npy_count(ds):
    d = ds_dir(ds) / "signal"
    assert d.is_dir(), f"missing {d}"
    n = sum(1 for _ in d.glob("*.npy"))
    assert ds["n"] is None or n == ds["n"], f"{ds['name']}: {n} .npy, expected {ds['n']}"


@pytest.mark.layer(3)
@DS_PARAMS
def test_image_dirs_count(ds):
    for sub in ("images_clean", "images_with_leads", "images_full"):
        d = ds_dir(ds) / sub
        assert d.is_dir(), f"missing {d}"
        n = sum(1 for _ in d.glob("*.png"))
        assert ds["n"] is None or n == ds["n"], f"{ds['name']}/{sub}: {n} .png, expected {ds['n']}"


@pytest.mark.layer(3)
@DS_PARAMS
def test_metadata_parquet_present(ds):
    p = ds_dir(ds) / "metadata.parquet"
    assert p.is_file(), f"missing {p}"
    df = load_metadata(ds)
    assert ds["n"] is None or len(df) == ds["n"], f"{ds['name']}: metadata rows={len(df)}, expected {ds['n']}"


@pytest.mark.layer(3)
@DS_PARAMS
def test_metadata_schema(ds):
    df = load_metadata(ds)
    required = {
        "ecg_id", "mrn", "label", "age", "gender",
        "original_filename", "signal_path",
        "image_clean_path", "image_with_leads_path", "image_full_path",
    }
    cols = set(df.columns)
    assert required.issubset(cols), f"{ds['name']}: metadata missing columns {required - cols}"
    assert pd.api.types.is_integer_dtype(df["label"]), f"{ds['name']}: label not int"
    assert df["original_filename"].is_unique, f"{ds['name']}: original_filename not unique"
    assert df["ecg_id"].is_unique, f"{ds['name']}: ecg_id not unique"


@pytest.mark.layer(3)
@DS_PARAMS
def test_metadata_label_dist_matches_csv(ds):
    df = load_metadata(ds)
    cb = load_cb_csv(ds)
    meta_dist = df["label"].value_counts().to_dict()
    csv_dist = cb["CompletelyBlocked"].astype(int).value_counts().to_dict()
    assert meta_dist == csv_dist, f"{ds['name']}: meta {meta_dist} vs csv {csv_dist}"


@pytest.mark.layer(4)
@DS_PARAMS
def test_metadata_with_omi_present(ds):
    p = ds_dir(ds) / "metadata_with_omi.parquet"
    assert p.is_file(), f"missing {p}"
    df = load_metadata_with_omi(ds)
    assert ds["n"] is None or len(df) == ds["n"], f"{ds['name']}: rows={len(df)}, expected {ds['n']}"
    assert "omi_label" in df.columns, f"{ds['name']}: omi_label column missing"
    assert "label" in df.columns, f"{ds['name']}: label (CB) column missing"


@pytest.mark.layer(4)
@DS_PARAMS
def test_omi_label_no_missing(ds):
    df = load_metadata_with_omi(ds)
    n_missing = int(df["omi_label"].isna().sum())
    assert n_missing == 0, f"{ds['name']}: {n_missing} unmatched omi_label rows"


@pytest.mark.layer(4)
@DS_PARAMS
def test_omi_dist_matches_csv(ds):
    df = load_metadata_with_omi(ds)
    omi = load_omi_csv(ds)
    meta_dist = df["omi_label"].dropna().astype(int).value_counts().to_dict()
    csv_dist  = omi["OMI"].astype(int).value_counts().to_dict()
    assert meta_dist == csv_dist, f"{ds['name']}: meta {meta_dist} vs csv {csv_dist}"


@pytest.mark.layer(5)
@DS_PARAMS
def test_filename_uniqueness(ds):
    df = load_metadata_with_omi(ds)
    assert df["original_filename"].is_unique, f"{ds['name']}: original_filename duplicates"
    assert df["ecg_id"].is_unique, f"{ds['name']}: ecg_id duplicates"


@pytest.mark.layer(5)
@DS_PARAMS
def test_signal_files_loadable_sample(ds):
    df = load_metadata_with_omi(ds)
    k = min(SAMPLE_N, len(df))
    sample = df.sample(n=k, random_state=42)
    for _, r in sample.iterrows():
        p = Path(r["signal_path"])
        assert p.is_file(), f"{ds['name']}: missing signal {p}"
        arr = np.load(str(p))
        assert arr.ndim == 2 and arr.shape[0] == 12 and arr.shape[1] > 0, \
            f"{ds['name']}: bad signal shape {arr.shape} for {p}"


@pytest.mark.layer(5)
@DS_PARAMS
def test_image_files_exist_and_nonempty_sample(ds):
    df = load_metadata_with_omi(ds)
    k = min(SAMPLE_N, len(df))
    sample = df.sample(n=k, random_state=42)
    for col in ("image_clean_path", "image_with_leads_path", "image_full_path"):
        for _, r in sample.iterrows():
            p = Path(r[col])
            assert p.is_file(), f"{ds['name']}/{col}: missing {p}"
            assert p.stat().st_size > 1024, f"{ds['name']}/{col}: too small {p}"


@pytest.mark.layer(5)
@DS_PARAMS
def test_demographics_sane(ds):
    df = load_metadata_with_omi(ds)
    if not ds["has_demographics"]:
        pytest.skip(f"{ds['name']} has no demographics")
    age = df["age"].dropna()
    if len(age) > 0:
        assert age.min() >= 0 and age.max() <= 120, \
            f"{ds['name']}: age out of [0,120] (min={age.min()}, max={age.max()})"
    g = set(df["gender"].dropna().unique())
    assert g.issubset({0, 1}), f"{ds['name']}: gender values {g} not in {{0,1}}"


@pytest.mark.layer(5)
@DS_PARAMS
def test_cb_x_omi_joint(ds, capsys):
    df = load_metadata_with_omi(ds)
    ct = pd.crosstab(df["label"], df["omi_label"], dropna=False)
    with capsys.disabled():
        print(f"\n[{ds['name']}] CB x OMI joint:\n{ct}\n")
    nonzero = (ct.values > 0).sum()
    assert nonzero >= 2, f"{ds['name']}: degenerate joint distribution {ct}"


import hashlib
from functools import lru_cache

CRITICAL_COLS = (
    "label", "omi_label", "original_filename", "ecg_id",
    "signal_path", "image_clean_path", "image_with_leads_path", "image_full_path",
)
BASELINE_TOL = 1e-6


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=None)
def _dat_hashes(ds_name: str) -> dict[str, str]:
    d = FA_DIR / ds_name / "raw" / "dat_files"
    return {p.stem: _sha256_file(p) for p in sorted(d.glob("*.dat"))}


@lru_cache(maxsize=None)
def _npy_hashes(ds_name: str) -> dict[str, str]:
    d = FA_DIR / ds_name / "signal"
    return {p.stem: _sha256_file(p) for p in sorted(d.glob("*.npy"))}


@lru_cache(maxsize=None)
def _baseline_stats(ds_name: str):
    d = FA_DIR / ds_name / "signal"
    rows = []
    max_abs_med = 0.0
    for p in sorted(d.glob("*.npy")):
        a = np.load(str(p))
        med = np.median(a, axis=1)
        mn  = a.mean(axis=1)
        mam = float(np.abs(med).max())
        mean_abs = float(np.abs(mn).max())
        max_abs_med = max(max_abs_med, mam)
        rows.append((p.stem, mam, mean_abs, mn.astype(float), med.astype(float)))
    return max_abs_med, rows


@pytest.mark.layer(6)
@DS_PARAMS
def test_no_missing_in_critical_columns(ds):
    df = load_metadata_with_omi(ds)
    bad = {c: int(df[c].isna().sum()) for c in CRITICAL_COLS if c in df.columns}
    nonzero = {c: n for c, n in bad.items() if n > 0}
    assert not nonzero, f"{ds['name']}: critical columns have nulls: {nonzero}"


@pytest.mark.layer(6)
@DS_PARAMS
def test_csv_no_filename_duplicates(ds):
    cb_dups  = int(load_cb_csv(ds)["Filename"].duplicated().sum())
    omi_dups = int(load_omi_csv(ds)["Filename"].duplicated().sum())
    assert cb_dups == 0,  f"{ds['name']}: CB CSV has {cb_dups} duplicate Filename"
    assert omi_dups == 0, f"{ds['name']}: OMI CSV has {omi_dups} duplicate Filename"


@pytest.mark.layer(6)
@DS_PARAMS
def test_signal_npy_content_unique(ds):
    hashes = _npy_hashes(ds["name"])
    n_total = len(hashes)
    n_unique = len(set(hashes.values()))
    assert n_unique == n_total, (
        f"{ds['name']}: signal npy content NOT unique "
        f"({n_total - n_unique} bit-exact duplicates among {n_total} files)"
    )


@pytest.mark.layer(6)
@DS_PARAMS
def test_dat_content_unique(ds):
    hashes = _dat_hashes(ds["name"])
    n_total = len(hashes)
    n_unique = len(set(hashes.values()))
    assert n_unique == n_total, (
        f"{ds['name']}: raw .dat content NOT unique "
        f"({n_total - n_unique} bit-exact duplicates among {n_total} files)"
    )


@pytest.mark.layer(6)
@DS_PARAMS
def test_signal_baseline_median_zero(ds):
    max_abs_med, _ = _baseline_stats(ds["name"])
    assert max_abs_med < BASELINE_TOL, (
        f"{ds['name']}: max |per-lead median| = {max_abs_med} >= tol {BASELINE_TOL}"
    )


@pytest.mark.layer(6)
def test_tj_zs_dat_content_disjoint():
    tj = set(_dat_hashes("<COHORT_EXT>").values())
    zs = set(_dat_hashes("<COHORT_INT>").values())
    common = tj & zs
    assert not common, (
        f"tj and zs share {len(common)} bit-exact .dat content hashes "
        f"(claimed disjoint at filename level - also disjoint at content level expected)"
    )


@pytest.mark.layer(6)
def test_merged_dat_content_equals_prefixed_sources():
    mg = _dat_hashes("<DATASET_NAME>")
    tj = _dat_hashes("<COHORT_EXT>")
    zs = _dat_hashes("<COHORT_INT>")
    mismatches = []
    for stem, h in mg.items():
        if stem.startswith("<EXT_PREFIX>"):
            src_stem = stem[4:]
            if src_stem not in tj:
                mismatches.append(f"merged <EXT_PREFIX>{src_stem} has no source in tj")
            elif tj[src_stem] != h:
                mismatches.append(f"hash mismatch for tj/{src_stem}")
        elif stem.startswith("<INT_PREFIX>"):
            src_stem = stem[4:]
            if src_stem not in zs:
                mismatches.append(f"merged <INT_PREFIX>{src_stem} has no source in zs")
            elif zs[src_stem] != h:
                mismatches.append(f"hash mismatch for zs/{src_stem}")
        else:
            mismatches.append(f"merged file {stem} has neither <EXT_PREFIX> nor <INT_PREFIX> prefix")
    assert not mismatches, (
        f"{len(mismatches)} merged-vs-source content mismatches; first 5: {mismatches[:5]}"
    )


@pytest.mark.layer(6)
@DS_PARAMS
def test_csv_column_null_rates(ds, capsys):
    cb  = load_cb_csv(ds)
    omi = load_omi_csv(ds)
    cb_nulls  = {c: int(cb[c].isna().sum())  for c in cb.columns}
    omi_nulls = {c: int(omi[c].isna().sum()) for c in omi.columns}
    with capsys.disabled():
        print(f"\n[{ds['name']}] CB CSV  nulls/col: {cb_nulls}")
        print(f"[{ds['name']}] OMI CSV nulls/col: {omi_nulls}")


@pytest.mark.layer(6)
@DS_PARAMS
def test_metadata_column_null_rates(ds, capsys):
    df = load_metadata_with_omi(ds)
    nulls = {c: int(df[c].isna().sum()) for c in df.columns}
    with capsys.disabled():
        print(f"\n[{ds['name']}] metadata_with_omi nulls/col: {nulls}")


@pytest.mark.layer(6)
@DS_PARAMS
def test_mrn_dup_count(ds, capsys):
    df = load_metadata_with_omi(ds)
    n_dup = int(df["mrn"].duplicated().sum())
    n_unique_mrn = int(df["mrn"].nunique())
    with capsys.disabled():
        print(f"\n[{ds['name']}] mrn: {n_unique_mrn} unique, {n_dup} duplicate-rows "
              f"(NOT a gate - same patient may have multiple admissions)")


@pytest.mark.layer(6)
@DS_PARAMS
def test_patient_name_dup_count(ds, capsys):
    cb = load_cb_csv(ds)
    if "name" not in cb.columns:
        pytest.skip("no name column")
    n_dup = int(cb["name"].duplicated().sum())
    n_unique = int(cb["name"].nunique())
    with capsys.disabled():
        print(f"\n[{ds['name']}] name (CB CSV): {n_unique} unique, {n_dup} duplicate-rows "
              f"(NOT a gate - same name may correspond to different patients or repeat ECGs)")


@pytest.mark.layer(6)
@DS_PARAMS
def test_signal_baseline_mean_stats(ds, capsys):
    _, rows = _baseline_stats(ds["name"])
    all_means = np.array([r[2] for r in rows])
    with capsys.disabled():
        print(f"\n[{ds['name']}] per-signal max(|per-lead mean|) over {len(rows)} signals:")
        print(f"  min={all_means.min():.4f}  median={np.median(all_means):.4f}  "
              f"mean={all_means.mean():.4f}  p99={np.percentile(all_means, 99):.4f}  "
              f"max={all_means.max():.4f}")


import sys as _sys
_sys.path.insert(0, str(PROJ_ROOT / "src"))
from ecg_classifier.converter import read_dat, derive_12_leads

EXPECTED_SHAPE = (12, 5000)
FLAT_STD_TOL = 0.01
EINTHOVEN_TOL = 1e-4
EINTHOVEN_SAMPLE = 50


@pytest.mark.layer(7)
@DS_PARAMS
def test_signal_length_exact(ds):
    d = FA_DIR / ds["name"] / "signal"
    bad = []
    for p in sorted(d.glob("*.npy")):
        a = np.load(str(p))
        if a.shape != EXPECTED_SHAPE:
            bad.append((p.name, a.shape))
            if len(bad) >= 5:
                break
    assert not bad, f"{ds['name']}: signals with shape != {EXPECTED_SHAPE}: {bad}"


@pytest.mark.layer(7)
@DS_PARAMS
def test_einthoven_raw_sample(ds):
    paths = sorted((FA_DIR / ds["name"] / "raw" / "dat_files").glob("*.dat"))[:EINTHOVEN_SAMPLE]
    max_err = 0.0
    for p in paths:
        ecg_12 = derive_12_leads(read_dat(str(p)))
        I, II, III = ecg_12[0], ecg_12[1], ecg_12[2]
        aVR, aVL, aVF = ecg_12[3], ecg_12[4], ecg_12[5]
        denom = max(float(np.abs(II).max()), 1.0)
        max_err = max(
            max_err,
            float(np.abs(III - (II - I)).max() / denom),
            float(np.abs(aVR - (-0.5 * (I + II))).max() / denom),
            float(np.abs(aVL - (I - 0.5 * II)).max() / denom),
            float(np.abs(aVF - (II - 0.5 * I)).max() / denom),
        )
    assert max_err < EINTHOVEN_TOL, \
        f"{ds['name']}: Einthoven/Goldberger max rel err {max_err} >= tol {EINTHOVEN_TOL}"


@pytest.mark.layer(7)
@DS_PARAMS
def test_cb_subset_of_omi(ds):
    df = load_metadata_with_omi(ds)
    n_bad = int(((df["label"] == 1) & (df["omi_label"] == 0)).sum())
    assert n_bad == 0, f"{ds['name']}: {n_bad} rows have CB=1 but OMI=0"


@pytest.mark.layer(7)
@DS_PARAMS
def test_no_majority_flat_leads(ds):
    d = FA_DIR / ds["name"] / "signal"
    n_total = 0
    n_flat3 = 0
    for p in sorted(d.glob("*.npy")):
        a = np.load(str(p))
        n_total += 1
        if (a.std(axis=1) < FLAT_STD_TOL).sum() >= 3:
            n_flat3 += 1
    rate = n_flat3 / max(n_total, 1)
    assert rate <= 0.005, f"{ds['name']}: {n_flat3}/{n_total} ({rate:.2%}) records with >=3 flat leads"


@pytest.mark.layer(7)
@DS_PARAMS
def test_v5v6_corr_median(ds, capsys):
    d = FA_DIR / ds["name"] / "signal"
    corrs = []
    for p in sorted(d.glob("*.npy")):
        a = np.load(str(p))
        v5, v6 = a[10], a[11]
        if v5.std() > 1e-6 and v6.std() > 1e-6:
            corrs.append(float(np.corrcoef(v5, v6)[0, 1]))
    med = float(np.median(corrs))
    with capsys.disabled():
        print(f"\n[{ds['name']}] V5-V6 correlation median = {med:.3f} (n={len(corrs)})")
    assert med > 0.3, f"{ds['name']}: V5-V6 median correlation {med} too low"


@pytest.mark.layer(7)
@DS_PARAMS
def test_recording_date_parseable_majority(ds, capsys):
    import re
    df = load_metadata_with_omi(ds)
    re_tj = re.compile(r"\.(\d{6})\.\d{6}")
    re_zs = re.compile(r"_(\d{4}-\d{2}-\d{2})")
    n_parsed = 0
    for fn in df["original_filename"].astype(str):
        s = fn[4:] if fn.startswith(("<EXT_PREFIX>", "<INT_PREFIX>")) else fn
        if re_tj.search(s) or re_zs.search(s):
            n_parsed += 1
    rate = n_parsed / len(df)
    with capsys.disabled():
        print(f"\n[{ds['name']}] recording-date parsed: {n_parsed}/{len(df)} ({rate:.2%})")
    assert rate >= 0.99, f"{ds['name']}: only {rate:.2%} filenames yield a date"


@pytest.mark.layer(7)
@DS_PARAMS
def test_patient_count_estimate(ds, capsys):
    cb = load_cb_csv(ds)
    if "name" not in cb.columns:
        pytest.skip("no name column")
    n_uniq = int(cb["name"].nunique())
    n_rec  = len(cb)
    with capsys.disabled():
        print(f"\n[{ds['name']}] patient (name) count: {n_uniq} unique / {n_rec} records "
              f"({n_uniq/n_rec:.0%} unique-patient ratio)")


import re as _re_l8


def _parse_dt_l8(fn: str):
    from datetime import datetime
    s = fn[4:] if fn.startswith(("<EXT_PREFIX>", "<INT_PREFIX>")) else fn
    m = _re_l8.search(r"\.(\d{6})\.(\d{6})", s)
    if m:
        try: return datetime.strptime(m.group(1) + m.group(2), "%y%m%d%H%M%S")
        except ValueError: return None
    m = _re_l8.search(r"_(\d{4}-\d{2}-\d{2})(\d{6})", s)
    if m:
        try: return datetime.strptime(m.group(1) + m.group(2), "%Y-%m-%d%H%M%S")
        except ValueError: return None
    return None


def _load_meta_qc_visits(ds):
    p = FA_DIR / ds["name"] / "metadata_with_omi_qc_visits.parquet"
    if not p.exists():
        pytest.fail(f"{ds['name']}: missing {p}. Run pipeline/07_check_patient_visits.py first.")
    return pd.read_parquet(p)


@pytest.mark.layer(8)
@DS_PARAMS
def test_name_duplicates_have_distinct_dat(ds):
    df = _load_meta_qc_visits(ds)
    if "patient_key" not in df.columns:
        pytest.skip("no patient_key")
    dat_hashes = _dat_hashes(ds["name"])

    def _stem(of: str) -> str:
        s = str(of).strip()
        return s[:-4] if s.endswith(".dat") else s

    df["_stem"] = df["original_filename"].astype(str).apply(_stem)
    df["_sha"]  = df["_stem"].map(dat_hashes)
    dupes = []
    for pk, g in df.dropna(subset=["patient_key"]).groupby("patient_key"):
        if len(g) > 1 and g["_sha"].nunique() != len(g):
            dupes.append((pk, len(g), g["_sha"].nunique()))
    assert not dupes, (
        f"{ds['name']}: {len(dupes)} patient names have bit-identical ECG dupes; "
        f"first 3: {dupes[:3]}"
    )


@pytest.mark.layer(8)
@DS_PARAMS
def test_name_duplicates_have_distinct_datetime(ds):
    df = _load_meta_qc_visits(ds)
    if "patient_key" not in df.columns or "recording_datetime" not in df.columns:
        pytest.skip("missing columns")
    dupes = []
    for pk, g in df.dropna(subset=["patient_key"]).groupby("patient_key"):
        if len(g) > 1:
            dts = g["recording_datetime"].dropna()
            if dts.nunique() != len(dts):
                dupes.append((pk, len(g), int(dts.nunique())))
    assert not dupes, (
        f"{ds['name']}: {len(dupes)} patient names have records sharing a datetime; "
        f"first 3: {dupes[:3]}"
    )


@pytest.mark.layer(8)
@DS_PARAMS
def test_visit_metadata_present(ds):
    df = _load_meta_qc_visits(ds)
    assert ds["n"] is None or len(df) == ds["n"], f"{ds['name']}: rows={len(df)} expected {ds['n']}"
    for c in ("visit_index", "visits_total", "recording_datetime", "gap_days_to_prev"):
        assert c in df.columns, f"{ds['name']}: column {c} missing"
    has_pk = df["patient_key"].notna()
    sub = df[has_pk]
    assert (sub["visit_index"] >= 1).all(), f"{ds['name']}: visit_index < 1"
    assert (sub["visit_index"] <= sub["visits_total"]).all(), \
        f"{ds['name']}: visit_index > visits_total"


@pytest.mark.layer(8)
@DS_PARAMS
def test_patient_visit_summary(ds, capsys):
    df = _load_meta_qc_visits(ds)
    if "patient_key" not in df.columns:
        pytest.skip("no patient_key")
    sub = df.dropna(subset=["patient_key"])
    n_patients = int(sub["patient_key"].nunique())
    n_repeats = int((sub.groupby("patient_key").size() > 1).sum())
    max_v = int(sub["visits_total"].max()) if len(sub) else 0
    with capsys.disabled():
        print(f"\n[{ds['name']}] {len(sub)} records / {n_patients} patients / "
              f"{n_repeats} with >=2 visits / max_visits={max_v}")


@pytest.mark.layer(8)
@DS_PARAMS
def test_same_name_distinct_mrn(ds, capsys):
    df = _load_meta_qc_visits(ds)
    if "patient_key" not in df.columns or "mrn" not in df.columns:
        pytest.skip("missing columns")
    n_flag = 0
    for _, g in df.dropna(subset=["patient_key"]).groupby("patient_key"):
        if g["mrn"].nunique() > 1:
            n_flag += 1
    with capsys.disabled():
        print(f"\n[{ds['name']}] same-name distinct-mrn (potential homonym OR multi-admission): "
              f"{n_flag} patient names")


@pytest.mark.layer(9)
@DS_PARAMS
def test_every_record_has_cb(ds):
    df = load_metadata_with_omi(ds)
    n_null = int(df["label"].isna().sum())
    assert n_null == 0, f"{ds['name']}: {n_null} records missing CB (label)"


@pytest.mark.layer(9)
@DS_PARAMS
def test_every_record_has_omi(ds):
    df = load_metadata_with_omi(ds)
    n_null = int(df["omi_label"].isna().sum())
    assert n_null == 0, f"{ds['name']}: {n_null} records missing OMI (omi_label)"


@pytest.mark.layer(9)
@DS_PARAMS
def test_no_silent_dat_drops(ds):
    meta = load_metadata_with_omi(ds)
    cb   = load_cb_csv(ds)
    omi  = load_omi_csv(ds)
    assert ds["n"] is None or len(meta) == ds["n"], f"{ds['name']}: meta rows {len(meta)} != expected {ds['n']}"
    assert ds["n"] is None or len(cb)   == ds["n"], f"{ds['name']}: CB rows {len(cb)} != expected {ds['n']}"
    assert ds["n"] is None or len(omi)  == ds["n"], f"{ds['name']}: OMI rows {len(omi)} != expected {ds['n']}"


@pytest.mark.layer(9)
@DS_PARAMS
def test_csv_filenames_equal_metadata(ds):
    meta_fn = set(load_metadata_with_omi(ds)["original_filename"].astype(str))
    cb_fn   = set(load_cb_csv(ds)["Filename"].astype(str))
    omi_fn  = set(load_omi_csv(ds)["Filename"].astype(str))
    assert meta_fn == cb_fn,  f"{ds['name']}: meta vs CB diff = {len(meta_fn ^ cb_fn)}"
    assert meta_fn == omi_fn, f"{ds['name']}: meta vs OMI diff = {len(meta_fn ^ omi_fn)}"


@pytest.mark.layer(9)
@DS_PARAMS
def test_label_values_binary(ds):
    df = load_metadata_with_omi(ds)
    cb_vals  = set(df["label"].dropna().astype(int).unique().tolist())
    omi_vals = set(df["omi_label"].dropna().astype(int).unique().tolist())
    assert cb_vals.issubset({0, 1}),  f"{ds['name']}: CB has rogue values {cb_vals - {0,1}}"
    assert omi_vals.issubset({0, 1}), f"{ds['name']}: OMI has rogue values {omi_vals - {0,1}}"


SPLIT_VALUES = {"train", "valid", "test", "external_test"}
SPLIT_TOL_PP = 3.0
CB_BALANCE_PP = 2.0
EXTERNAL_TEST_N = None


def _load_meta_final():
    p = FA_DIR / "<DATASET_NAME>" / "metadata_final.parquet"
    if not p.exists():
        pytest.fail(f"missing {p}. Run pipeline/09_split_dataset.py first.")
    return pd.read_parquet(p)


@pytest.mark.layer(10)
def test_split_column_present():
    df = _load_meta_final()
    assert "split" in df.columns, "split column missing"
    vals = set(df["split"].dropna().unique().tolist())
    assert vals.issubset(SPLIT_VALUES), f"unexpected split values: {vals - SPLIT_VALUES}"
    assert df["split"].notna().all(), f"{int(df['split'].isna().sum())} rows missing split"


@pytest.mark.layer(10)
def test_split_sum_equals_total():
    df = _load_meta_final()
    counts = df["split"].value_counts().to_dict()
    assert sum(counts.values()) == len(df), f"sum {sum(counts.values())} != {len(df)}"


@pytest.mark.layer(10)
def test_no_patient_overlap_between_splits():
    df = _load_meta_final()
    sets = {s: set(df[df["split"] == s]["patient_key"].dropna()) for s in ["train", "valid", "test"]}
    overlaps = {
        ("train", "valid"): sets["train"] & sets["valid"],
        ("train", "test"):  sets["train"] & sets["test"],
        ("valid", "test"):  sets["valid"] & sets["test"],
    }
    bad = {k: len(v) for k, v in overlaps.items() if v}
    assert not bad, f"patient_key overlaps across splits: {bad}"


@pytest.mark.layer(10)
def test_all_tj_records_in_external_test():
    df = _load_meta_final()
    tj = df[df["original_filename"].astype(str).str.startswith("<EXT_PREFIX>")]
    bad = tj[tj["split"] != "external_test"]
    assert len(bad) == 0, f"{len(bad)} tj records NOT in external_test"


@pytest.mark.layer(10)
def test_all_zs_records_in_internal_splits():
    df = _load_meta_final()
    zs = df[df["original_filename"].astype(str).str.startswith("<INT_PREFIX>")]
    bad = zs[~zs["split"].isin({"train", "valid", "test"})]
    assert len(bad) == 0, f"{len(bad)} zs records not in train/valid/test"


@pytest.mark.layer(10)
def test_zs_split_sizes_within_tolerance():
    df = _load_meta_final()
    zs = df[df["original_filename"].astype(str).str.startswith("<INT_PREFIX>")]
    n = len(zs)
    target = {"train": 0.70, "valid": 0.10, "test": 0.20}
    deviations = {}
    for split, frac in target.items():
        actual = (zs["split"] == split).sum() / n
        dev = abs(actual - frac) * 100
        deviations[split] = (actual * 100, dev)
        if dev > SPLIT_TOL_PP:
            pytest.fail(f"zs {split} size {actual:.1%} deviates {dev:.2f}pp from {frac:.0%} (tol {SPLIT_TOL_PP}pp)")


@pytest.mark.layer(10)
def test_cb_pos_pct_balanced():
    df = _load_meta_final()
    zs = df[df["original_filename"].astype(str).str.startswith("<INT_PREFIX>")]
    overall_pct = (zs["label"] == 1).mean() * 100
    bad = []
    for split in ("train", "valid", "test"):
        sub = zs[zs["split"] == split]
        pct = (sub["label"] == 1).mean() * 100
        if abs(pct - overall_pct) > CB_BALANCE_PP:
            bad.append((split, pct, overall_pct))
    assert not bad, f"CB pos% imbalanced (tol {CB_BALANCE_PP}pp): {bad}"


@pytest.mark.layer(10)
def test_external_test_count():
    df = _load_meta_final()
    n = int((df["split"] == "external_test").sum())
    assert EXTERNAL_TEST_N is None or n == EXTERNAL_TEST_N, f"external_test n={n} != {EXTERNAL_TEST_N}"


@pytest.mark.layer(10)
def test_omi_balance_achieved(capsys):
    df = _load_meta_final()
    zs = df[df["original_filename"].astype(str).str.startswith("<INT_PREFIX>")]
    overall = (zs["omi_label"] == 1).mean() * 100
    pcts = {}
    for split in ("train", "valid", "test"):
        sub = zs[zs["split"] == split]
        pcts[split] = (sub["omi_label"] == 1).mean() * 100
    max_gap = max(pcts.values()) - min(pcts.values())
    with capsys.disabled():
        print(f"\n[split] OMI pos% per zs split: overall={overall:.2f}, "
              f"train={pcts['train']:.2f}, valid={pcts['valid']:.2f}, "
              f"test={pcts['test']:.2f}, max_pairwise_gap={max_gap:.2f}pp")


@pytest.mark.layer(10)
def test_demographics_documented(capsys):
    df = _load_meta_final()
    age_null  = int(df["age"].isna().sum())
    n         = len(df)
    gender_unique = set(df["gender"].dropna().unique().tolist())
    with capsys.disabled():
        print(f"\n[split] age missing: {age_null}/{n} ({100*age_null/n:.1f}%); "
              f"gender values: {gender_unique} - demographics NOT used for stratification.")
