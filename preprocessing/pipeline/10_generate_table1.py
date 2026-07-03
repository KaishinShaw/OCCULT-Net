from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal

import os as _os
ROOT = Path(_os.environ.get("ECG_ROOT", Path(__file__).resolve().parents[2]))
DS_DIR = ROOT / "<ANALYSIS_ROOT>" / "<DATASET_NAME>"
PAPER = ROOT / "<ANALYSIS_ROOT>" / "paper"

SPLIT_ORDER = ("train", "valid", "test", "external_test")
SPLIT_LABEL = {
    "train":         "Train",
    "valid":         "Validation",
    "test":          "Internal Test",
    "external_test": "External Test <EXT_SITE>",
}


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    from math import sqrt
    z = 1.96 if alpha == 0.05 else 2.576
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def fmt_pct_ci(k: int, n: int) -> str:
    lo, hi = wilson_ci(k, n)
    if n == 0:
        return "-"
    return f"{k} ({100*k/n:.1f} % [{100*lo:.1f}, {100*hi:.1f}])"


def fmt_median_iqr(arr: np.ndarray) -> str:
    if len(arr) == 0:
        return "-"
    return f"{np.median(arr):.1f} [{np.percentile(arr, 25):.1f}, {np.percentile(arr, 75):.1f}]"


def fmt_mean_sd(arr: np.ndarray) -> str:
    if len(arr) == 0:
        return "-"
    return f"{arr.mean():.1f} +/- {arr.std():.1f}"


def build_rows(df: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []

    def per_split(fn):
        return {s: fn(df[df["split"] == s]) for s in SPLIT_ORDER}

    n_total = len(df)
    per_n = per_split(len)
    per_pat = per_split(lambda x: int(x["patient_key"].dropna().nunique()) if "patient_key" in x.columns else 0)

    rows.append({
        "Characteristic": "Records, n",
        **{SPLIT_LABEL[s]: f"{per_n[s]:,}" for s in SPLIT_ORDER},
        "Total": f"{n_total:,}",
        "p-value": "-",
    })

    rows.append({
        "Characteristic": "Patients, n",
        **{SPLIT_LABEL[s]: f"{per_pat[s]:,}" for s in SPLIT_ORDER},
        "Total": f"{int(df['patient_key'].dropna().nunique()):,}",
        "p-value": "-",
    })

    src_lookup = {
        "train":         "<INT_SITE>",
        "valid":         "<INT_SITE>",
        "test":          "<INT_SITE>",
        "external_test": "<EXT_SITE>",
    }
    rows.append({
        "Characteristic": "Source center",
        **{SPLIT_LABEL[s]: src_lookup[s] for s in SPLIT_ORDER},
        "Total": "Both",
        "p-value": "-",
    })

    n_age_missing = int(df["age"].isna().sum())
    age_note = f"n/a (column 100 % null in source CSVs)"
    rows.append({
        "Characteristic": "Age, mean +/- SD",
        **{SPLIT_LABEL[s]: age_note for s in SPLIT_ORDER},
        "Total": f"all null (n={n_age_missing}/{n_total})",
        "p-value": "-",
    })

    gender_unique = set(df["gender"].dropna().unique().tolist())
    gender_note = "n/a (sex column empty in source CSVs)" if gender_unique == {0} else str(gender_unique)
    rows.append({
        "Characteristic": "Gender, n (%)",
        **{SPLIT_LABEL[s]: gender_note for s in SPLIT_ORDER},
        "Total": gender_note,
        "p-value": "-",
    })

    cb_split = {s: ((df["split"] == s) & (df["label"] == 1)).sum() for s in SPLIT_ORDER}
    cb_total = int((df["label"] == 1).sum())
    table = np.array([[cb_split[s], per_n[s] - cb_split[s]] for s in SPLIT_ORDER])
    _, p_cb, _, _ = chi2_contingency(table)
    rows.append({
        "Characteristic": "CB-positive, n (%, 95 % CI)",
        **{SPLIT_LABEL[s]: fmt_pct_ci(int(cb_split[s]), per_n[s]) for s in SPLIT_ORDER},
        "Total": fmt_pct_ci(cb_total, n_total),
        "p-value": f"{p_cb:.3g}",
    })

    omi_split = {s: ((df["split"] == s) & (df["omi_label"] == 1)).sum() for s in SPLIT_ORDER}
    omi_total = int((df["omi_label"] == 1).sum())
    table = np.array([[omi_split[s], per_n[s] - omi_split[s]] for s in SPLIT_ORDER])
    _, p_omi, _, _ = chi2_contingency(table)
    rows.append({
        "Characteristic": "OMI-positive, n (%, 95 % CI)",
        **{SPLIT_LABEL[s]: fmt_pct_ci(int(omi_split[s]), per_n[s]) for s in SPLIT_ORDER},
        "Total": fmt_pct_ci(omi_total, n_total),
        "p-value": f"{p_omi:.3g}",
    })

    def _dates(x):
        d = pd.to_datetime(x["recording_date"], errors="coerce")
        d = d.dropna()
        return (d.min().strftime("%Y-%m-%d"), d.max().strftime("%Y-%m-%d")) if len(d) else ("-", "-")
    date_range = per_split(_dates)
    d_all = pd.to_datetime(df["recording_date"], errors="coerce").dropna()
    rows.append({
        "Characteristic": "Recording date range",
        **{SPLIT_LABEL[s]: f"{date_range[s][0]} -> {date_range[s][1]}" for s in SPLIT_ORDER},
        "Total": f"{d_all.min().strftime('%Y-%m-%d')} -> {d_all.max().strftime('%Y-%m-%d')}",
        "p-value": "-",
    })

    def _ecgs(x):
        if "patient_key" not in x.columns or x["patient_key"].dropna().empty:
            return np.array([])
        return x.groupby("patient_key").size().values
    epp = per_split(_ecgs)
    epp_total = _ecgs(df)
    arrays = [epp[s] for s in SPLIT_ORDER if len(epp[s]) > 0]
    if len(arrays) >= 2:
        _, p_epp = kruskal(*arrays)
        p_epp_s = f"{p_epp:.3g}"
    else:
        p_epp_s = "-"
    rows.append({
        "Characteristic": "ECGs per patient, median [IQR]",
        **{SPLIT_LABEL[s]: fmt_median_iqr(epp[s]) for s in SPLIT_ORDER},
        "Total": fmt_median_iqr(epp_total),
        "p-value": p_epp_s,
    })

    rows.append({
        "Characteristic": "ECGs per patient, max",
        **{SPLIT_LABEL[s]: (str(int(epp[s].max())) if len(epp[s]) else "-") for s in SPLIT_ORDER},
        "Total": str(int(epp_total.max())) if len(epp_total) else "-",
        "p-value": "-",
    })

    if "signal_qc_pass" in df.columns:
        qc_pass = {s: int(df[(df["split"] == s) & (df["signal_qc_pass"])].shape[0]) for s in SPLIT_ORDER}
        qc_total = int(df["signal_qc_pass"].sum())
        table = np.array([[qc_pass[s], per_n[s] - qc_pass[s]] for s in SPLIT_ORDER])
        try:
            _, p_qc, _, _ = chi2_contingency(table)
            p_qc_s = f"{p_qc:.3g}"
        except Exception:
            p_qc_s = "-"
        rows.append({
            "Characteristic": "Signal QC pass, n (%)",
            **{SPLIT_LABEL[s]: f"{qc_pass[s]} ({100*qc_pass[s]/per_n[s]:.2f} %)" for s in SPLIT_ORDER},
            "Total": f"{qc_total} ({100*qc_total/n_total:.2f} %)",
            "p-value": p_qc_s,
        })

        if "reject_reasons" in df.columns:
            def _count_reason(x, tag):
                return int(x["reject_reasons"].fillna("").str.contains(tag, regex=False).sum())
            for tag, label in [("clip>20%", "Flagged: severe clipping"),
                                ("flat>=3",  "Flagged: >=3 flat leads"),
                                ("n_peaks<5", "Flagged: < 5 R-peaks")]:
                vals = {s: _count_reason(df[df["split"] == s], tag) for s in SPLIT_ORDER}
                rows.append({
                    "Characteristic": label,
                    **{SPLIT_LABEL[s]: str(vals[s]) for s in SPLIT_ORDER},
                    "Total": str(_count_reason(df, tag)),
                    "p-value": "-",
                })

    return rows


def render_csv(rows: list[dict]) -> pd.DataFrame:
    cols = ["Characteristic"] + [SPLIT_LABEL[s] for s in SPLIT_ORDER] + ["Total", "p-value"]
    return pd.DataFrame(rows, columns=cols)


def main() -> None:
    src = DS_DIR / "metadata_final.parquet"
    if not src.exists():
        sys.exit(f"missing {src}. Run pipeline/09_split_dataset.py first.")
    df = pd.read_parquet(src)
    print(f"Loaded {len(df)} rows from {src.name}")

    PAPER.mkdir(parents=True, exist_ok=True)
    rows = build_rows(df)

    render_csv(rows).to_csv(PAPER / "table1.csv", index=False)
    print(f"  wrote {PAPER / 'table1.csv'}")


if __name__ == "__main__":
    main()
