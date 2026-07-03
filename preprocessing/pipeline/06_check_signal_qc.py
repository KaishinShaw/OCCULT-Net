from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _pipeline_utils import du, dataset_names
from ecg_processing.converter import read_dat, derive_12_leads

DATASETS = dataset_names(["<DATASET_NAME>", "<COHORT_EXT>", "<COHORT_INT>"])
EXPECTED_N = {}

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_II = 1
LEAD_V5, LEAD_V6 = 10, 11
EXPECTED_SHAPE = (12, 5000)
FS = 500

FLAT_STD_TOL       = 0.01
CLIP_LIMIT         = 10.0
CLIP_RATE_WARN     = 0.05
CLIP_RATE_REJECT   = 0.20
HR_MIN, HR_MAX     = 30, 220
N_PEAKS_MIN        = 5
N_PEAKS_UNREADABLE = 2
PLINE_FREQ         = 50.0
PLINE_RATIO_WARN   = 0.05
V5V6_CORR_MIN      = 0.3
FLAT_REJECT_COUNT  = 3
EINTHOVEN_TOL      = 1e-4

def _is_reject(row: dict) -> tuple[bool, list[str]]:
    reasons = []
    if not row["length_ok"]:                              reasons.append("bad_length")
    if row["flat_lead_count"] >= FLAT_REJECT_COUNT:       reasons.append(f"flat>={FLAT_REJECT_COUNT}")
    if row["clip_rate_max"] > CLIP_RATE_REJECT:           reasons.append(f"clip>{CLIP_RATE_REJECT:.0%}")
    brady_readable = (row["n_peaks"] >= N_PEAKS_UNREADABLE
                      and row["flat_lead_count"] < FLAT_REJECT_COUNT)
    if row["n_peaks"] < N_PEAKS_MIN and not brady_readable:
        reasons.append(f"n_peaks<{N_PEAKS_MIN}_unreadable")
    return (len(reasons) > 0, reasons)


def _signal_qc(p: str) -> dict:
    a = np.load(p).astype(np.float32)
    ecg_id = Path(p).stem
    out: dict = {"ecg_id": ecg_id}

    out["shape_rows"], out["shape_cols"] = int(a.shape[0]), int(a.shape[1])
    out["length_ok"] = (a.shape == EXPECTED_SHAPE)
    if not out["length_ok"]:
        for fld in ("flat_lead_count", "clip_rate_max", "n_peaks",
                    "hr_estimate", "pline_ratio", "v5v6_corr", "einthoven_rel_err"):
            out[fld] = np.nan
        for i in range(12):
            out[f"std_lead_{i:02d}"] = np.nan
            out[f"clip_rate_lead_{i:02d}"] = np.nan
        return out

    stds = a.std(axis=1)
    flat = stds < FLAT_STD_TOL
    out["flat_lead_count"] = int(flat.sum())
    for i in range(12):
        out[f"std_lead_{i:02d}"] = float(stds[i])

    clip_rates = (np.abs(a) >= CLIP_LIMIT - 1e-3).mean(axis=1)
    out["clip_rate_max"] = float(clip_rates.max())
    for i in range(12):
        out[f"clip_rate_lead_{i:02d}"] = float(clip_rates[i])

    out["einthoven_rel_err"] = np.nan

    sig = a[LEAD_II]
    thresh = max(0.3, float(np.percentile(np.abs(sig), 90)) * 0.4)
    peaks, _ = find_peaks(sig, height=thresh, distance=100)
    n_peaks = int(len(peaks))
    out["n_peaks"] = n_peaks
    if n_peaks >= 2:
        rr_intervals = np.diff(peaks) / FS
        hr = float(60.0 / float(np.median(rr_intervals)))
    elif n_peaks == 1:
        hr = float(60.0 * n_peaks / (EXPECTED_SHAPE[1] / FS))
    else:
        hr = 0.0
    out["hr_estimate"] = hr

    fft_mag = np.abs(np.fft.rfft(a, axis=1))
    freqs = np.fft.rfftfreq(a.shape[1], d=1.0 / FS)
    total_power = (fft_mag ** 2).sum(axis=1)
    pline_mask = (freqs >= 49.0) & (freqs <= 51.0)
    pline_power = (fft_mag[:, pline_mask] ** 2).sum(axis=1)
    ratio = np.divide(pline_power, total_power, out=np.zeros_like(pline_power),
                      where=total_power > 0)
    out["pline_ratio"] = float(ratio.max())

    v5 = a[LEAD_V5]; v6 = a[LEAD_V6]
    if v5.std() > 1e-6 and v6.std() > 1e-6:
        out["v5v6_corr"] = float(np.corrcoef(v5, v6)[0, 1])
    else:
        out["v5v6_corr"] = 0.0

    return out


def run_signal_qc(ds_dir: Path, workers: int = 8) -> pd.DataFrame:
    paths = sorted((ds_dir / "signal").glob("*.npy"))
    print(f"[{ds_dir.name}] running signal QC on {len(paths)} files (workers={workers})...",
          flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_signal_qc, [str(p) for p in paths], chunksize=64))
    df = pd.DataFrame(rows)
    return df


RE_TJ_DATE = re.compile(r"\.(\d{6})\.\d{6}")
RE_ZS_DATE = re.compile(r"_(\d{4}-\d{2}-\d{2})")


def parse_recording_date(orig_filename: str) -> date | None:
    s = orig_filename
    if s.startswith("<EXT_PREFIX>"): s = s[4:]
    elif s.startswith("<INT_PREFIX>"): s = s[4:]
    m = RE_TJ_DATE.search(s)
    if m:
        try:
            return datetime.strptime(m.group(1), "%y%m%d").date()
        except ValueError:
            return None
    m = RE_ZS_DATE.search(s)
    if m:
        try:
            return datetime.strptime(m.group(1), "%Y-%m-%d").date()
        except ValueError:
            return None
    return None


def collect(ds_dir: Path, workers: int = 8) -> dict:
    name = ds_dir.name
    expected = EXPECTED_N.get(name)
    raw = ds_dir / "raw"
    meta = pd.read_parquet(ds_dir / "metadata_with_omi.parquet")
    cb_csv = pd.read_csv(raw / "CB_label.csv")
    omi_csv = pd.read_csv(raw / "OMI_label.csv")

    qc = run_signal_qc(ds_dir, workers=workers)
    qc = qc.merge(meta[["ecg_id", "original_filename", "label", "omi_label", "mrn"]],
                  on="ecg_id", how="left")

    rejects, reasons = [], []
    for _, r in qc.iterrows():
        is_rej, why = _is_reject(r)
        rejects.append(is_rej)
        reasons.append(",".join(why) if why else "")
    qc["reject"] = rejects
    qc["reject_reasons"] = reasons
    qc["signal_qc_pass"] = ~qc["reject"]

    sample_dat = sorted((raw / "dat_files").glob("*.dat"))[:50]
    eintho_errs = []
    for p in sample_dat:
        ecg_8 = read_dat(str(p))
        ecg_12 = derive_12_leads(ecg_8)
        I, II, III = ecg_12[0], ecg_12[1], ecg_12[2]
        aVR, aVL, aVF = ecg_12[3], ecg_12[4], ecg_12[5]
        denom = max(float(np.abs(II).max()), 1.0)
        e1 = float(np.abs(III - (II - I)).max() / denom)
        e2 = float(np.abs(aVR - (-0.5 * (I + II))).max() / denom)
        e3 = float(np.abs(aVL - (I - 0.5 * II)).max() / denom)
        e4 = float(np.abs(aVF - (II - 0.5 * I)).max() / denom)
        eintho_errs.append(max(e1, e2, e3, e4))
    eintho_max = max(eintho_errs) if eintho_errs else 0.0

    cb1_omi0 = int(((meta["label"] == 1) & (meta["omi_label"] == 0)).sum())

    if "name" in cb_csv.columns:
        n_unique_name = int(cb_csv["name"].nunique())
    else:
        n_unique_name = -1

    rec_dates = meta["original_filename"].astype(str).apply(parse_recording_date)
    n_parsed = int(rec_dates.notna().sum())
    if n_parsed > 0:
        dmin, dmax = rec_dates.dropna().min(), rec_dates.dropna().max()
    else:
        dmin, dmax = None, None

    n = len(qc)
    n_flat_any        = int((qc["flat_lead_count"] >= 1).sum())
    n_flat_ge3        = int((qc["flat_lead_count"] >= FLAT_REJECT_COUNT).sum())
    n_clip_warn       = int((qc["clip_rate_max"] > CLIP_RATE_WARN).sum())
    n_clip_reject     = int((qc["clip_rate_max"] > CLIP_RATE_REJECT).sum())
    n_hr_inrange      = int(((qc["hr_estimate"] >= HR_MIN) & (qc["hr_estimate"] <= HR_MAX)).sum())
    n_npeaks_low      = int((qc["n_peaks"] < N_PEAKS_MIN).sum())
    n_pline_warn      = int((qc["pline_ratio"] > PLINE_RATIO_WARN).sum())
    n_length_bad      = int((~qc["length_ok"]).sum())
    v5v6_med          = float(qc["v5v6_corr"].median())

    n_reject = int(qc["reject"].sum())
    pass_rate = (1 - n_reject / n) if n > 0 else 0.0

    qc.to_csv(ds_dir / "signal_qc_per_signal.csv", index=False)
    qc[qc["reject"]].to_csv(ds_dir / "signal_qc_rejects.csv", index=False)

    aug = meta.copy()
    aug["patient_key"]      = cb_csv.set_index("Filename").reindex(
                                aug["original_filename"])["name"].values \
                                if "name" in cb_csv.columns else None
    aug["recording_date"]   = rec_dates.values
    aug = aug.merge(qc[["ecg_id", "length_ok", "flat_lead_count", "clip_rate_max",
                        "n_peaks", "hr_estimate", "pline_ratio", "v5v6_corr",
                        "einthoven_rel_err", "signal_qc_pass", "reject_reasons"]],
                    on="ecg_id", how="left")
    aug.to_parquet(ds_dir / "metadata_with_omi_qc.parquet", index=False)

    return {
        "name": name, "expected": expected if expected is not None else n, "n": n,
        "cb1_omi0": cb1_omi0,
        "n_unique_name": n_unique_name,
        "rec_parsed": n_parsed, "rec_min": dmin, "rec_max": dmax,
        "n_flat_any": n_flat_any, "n_flat_ge3": n_flat_ge3,
        "n_clip_warn": n_clip_warn, "n_clip_reject": n_clip_reject,
        "n_hr_inrange": n_hr_inrange, "n_npeaks_low": n_npeaks_low,
        "n_pline_warn": n_pline_warn,
        "n_length_bad": n_length_bad,
        "eintho_max": eintho_max, "eintho_sample_n": len(sample_dat),
        "v5v6_med": v5v6_med,
        "n_reject": n_reject, "pass_rate": pass_rate,
        "qc": qc, "meta": meta, "aug": aug,
        "disk": du(ds_dir),
    }


def render_one(rep: dict, out_dir: Path) -> None:
    n = rep["n"]
    print(f"[{rep['name']}] signal QC: pass_rate={100*rep['pass_rate']:.2f}% "
          f"({n - rep['n_reject']}/{n} kept, {rep['n_reject']} flagged); CSV + parquet written")


def render_summary(root: Path, workers: int = 8) -> None:
    reps = {ds: collect(root / ds, workers=workers) for ds in DATASETS}
    for ds, rep in reps.items():
        render_one(rep, root / ds)

    overall = all((r["n_length_bad"] == 0 and r["eintho_max"] < EINTHOVEN_TOL and r["cb1_omi0"] == 0)
                  for r in reps.values())
    print(f"signal-QC cross-dataset strict gates: {'ALL PASS' if overall else 'SOME FAIL'}")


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
