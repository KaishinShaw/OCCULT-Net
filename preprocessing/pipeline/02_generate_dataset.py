
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ecg_processing.converter import read_dat, derive_12_leads, convert_single_file
from ecg_processing.signal_preprocessing import preprocess_signal


def process_one(dat_path, ecg_id, output_dir, dpi=150, per_lead=False, highpass_cutoff=0.05):
    try:
        ecg_8 = read_dat(str(dat_path))
        ecg_12 = derive_12_leads(ecg_8)

        signal = preprocess_signal(ecg_12, per_lead=per_lead, highpass_cutoff=highpass_cutoff)
        sig_path = output_dir / "signal" / f"{ecg_id}.npy"
        np.save(str(sig_path), signal)

        for style in ["clean", "with_leads", "full"]:
            img_path = output_dir / f"images_{style}" / f"{ecg_id}.png"
            convert_single_file(str(dat_path), str(img_path), style=style, dpi=dpi,
                                highpass_cutoff=highpass_cutoff)

        return ecg_id, None
    except Exception as e:
        return ecg_id, str(e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dat-dir", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output-dir", default="data/generated")
    parser.add_argument("--label-column", default="CompletelyBlocked")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--per-lead-norm", action="store_true")
    parser.add_argument("--highpass-cutoff", type=float, default=0.05)
    args = parser.parse_args()

    dat_dir = Path(args.dat_dir)
    output_dir = Path(args.output_dir)

    for sub in ["signal", "images_clean", "images_with_leads", "images_full"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    df_labels = pd.read_csv(args.labels)
    print(f"Loaded {len(df_labels)} label rows")
    print(f"  Columns: {list(df_labels.columns)}")

    records = []
    for _, row in df_labels.iterrows():
        filename = str(row["Filename"])
        lookup_name = filename[:-4] if filename.endswith(".dat") else filename
        dat_file = dat_dir / f"{lookup_name}.dat"
        if not dat_file.exists():
            continue
        records.append({
            "dat_path": str(dat_file),
            "original_filename": filename,
            "mrn": str(row.get("mrn", row["Filename"])),
            "label": int(row[args.label_column]),
            "age": float(row["age"]) if pd.notna(row.get("age")) else np.nan,
            "gender": 1 if row.get("sex") == "male" else 0,
            "patient_name": str(row.get("name", "")),
        })

    records.sort(key=lambda r: r["mrn"])
    print(f"Matched {len(records)} DAT files to labels")

    for i, rec in enumerate(records):
        rec["ecg_id"] = f"ecg_{i:04d}"

    print(f"Processing {len(records)} files with {args.workers} workers...")
    errors = []
    done = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for rec in records:
            f = executor.submit(
                process_one,
                Path(rec["dat_path"]), rec["ecg_id"], output_dir, args.dpi,
                args.per_lead_norm, args.highpass_cutoff,
            )
            futures[f] = rec["ecg_id"]

        for f in as_completed(futures):
            ecg_id, err = f.result()
            done += 1
            if err:
                errors.append((ecg_id, err))
            if done % 50 == 0 or done == len(records):
                print(f"  {done}/{len(records)} processed ({len(errors)} errors)")

    rows = []
    for rec in records:
        ecg_id = rec["ecg_id"]
        sig_path = f"{args.output_dir}/signal/{ecg_id}.npy"
        if not Path(sig_path).exists():
            continue
        rows.append({
            "ecg_id": ecg_id,
            "mrn": rec["mrn"],
            "label": rec["label"],
            "age": rec["age"],
            "gender": rec["gender"],
            "original_filename": rec["original_filename"],
            "signal_path": sig_path,
            "image_clean_path": f"{args.output_dir}/images_clean/{ecg_id}.png",
            "image_with_leads_path": f"{args.output_dir}/images_with_leads/{ecg_id}.png",
            "image_full_path": f"{args.output_dir}/images_full/{ecg_id}.png",
        })

    df = pd.DataFrame(rows)
    metadata_path = output_dir / "metadata.parquet"
    df.to_parquet(str(metadata_path), index=False)

    print(f"\nDataset generated:")
    print(f"  Samples: {len(df)}")
    print(f"  Labels: {df['label'].value_counts().to_dict()}")
    print(f"  Errors: {len(errors)}")
    if errors:
        print(f"  First 5 errors: {errors[:5]}")
    print(f"  Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
