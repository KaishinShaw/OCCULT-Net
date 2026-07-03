from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("ECG_ROOT", Path(__file__).resolve().parents[1]))
SRC  = ROOT / os.environ.get("ECG_DATASET_DIR", "<DATASET_DIR>")
DST  = ROOT / os.environ.get("ECG_FEED_DIR", "<FEED_DIR>")

SPLITS = ("train", "valid", "test", "external_test")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-flagged", action="store_true")
    ap.add_argument("--drop-eval-flagged", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.include_flagged:
        qc_mode = "INCLUDE flagged (no filter, any split)"
    elif args.drop_eval_flagged:
        qc_mode = "DROP signal_qc_pass=False from ALL splits (legacy)"
    else:
        qc_mode = "DROP signal_qc_pass=False from TRAIN only (eval splits untouched)"
    print(f"Source:      {SRC}")
    print(f"Destination: {DST}")
    print(f"QC filter:   {qc_mode}\n")

    rows = []
    for s in SPLITS:
        src_pq = SRC / f"split_{s}.parquet"
        if not src_pq.exists():
            sys.exit(f"missing {src_pq}; run preprocessing/pipeline/09_split_dataset.py first")
        df = pd.read_parquet(src_pq)
        n_before = len(df)
        n_flagged = int((~df["signal_qc_pass"]).sum())
        apply_qc = (not args.include_flagged) and (s == "train" or args.drop_eval_flagged)
        if apply_qc:
            df = df[df["signal_qc_pass"]].copy()
        n_after = len(df)
        flagged_kept = int((~df["signal_qc_pass"]).sum())

        cb_pos = int((df["label"] == 1).sum())
        omi_pos = int((df["omi_label"] == 1).sum())
        rows.append({"split": s, "n_before": n_before, "n_after": n_after,
                     "dropped": n_before - n_after,
                     "flagged": n_flagged, "flagged_kept": flagged_kept,
                     "cb_pos": cb_pos, "cb_pos_pct": 100*cb_pos/max(n_after,1),
                     "omi_pos": omi_pos, "omi_pos_pct": 100*omi_pos/max(n_after,1)})

        if not args.dry_run:
            out_dir = DST / s
            out_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out_dir / "metadata.parquet", index=False)

    print(pd.DataFrame(rows).to_string(index=False))
    total_before = sum(r["n_before"] for r in rows)
    total_after  = sum(r["n_after"]  for r in rows)
    print(f"\nTotal: {total_before} -> {total_after} (dropped {total_before - total_after})")

    if not args.dry_run:
        print(f"\nWrote {len(SPLITS)} metadata.parquet files under {DST}")


if __name__ == "__main__":
    main()
