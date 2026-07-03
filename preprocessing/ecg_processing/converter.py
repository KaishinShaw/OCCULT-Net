
import os
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
    from .signal_preprocessing import highpass_filter
except ImportError:
    from signal_preprocessing import highpass_filter

try:
    import ecg_plot
    ECG_PLOT_AVAILABLE = True
except ImportError:
    ECG_PLOT_AVAILABLE = False

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

    def tqdm(iterable, desc=""):
        total = len(iterable) if hasattr(iterable, '__len__') else None
        for i, item in enumerate(iterable):
            if total:
                print(f"\r{desc}: {i+1}/{total}", end="", flush=True)
            yield item
        print()


def read_dat(file_path: str) -> np.ndarray:
    data = np.fromfile(file_path, dtype="<i2")
    expected = 8 * 5000
    if data.size != expected:
        raise ValueError(
            f"{file_path}: expected {expected} int16 samples (8 leads x 5000), "
            f"got {data.size} - truncated or wrong format."
        )
    return data.reshape(8, 5000).astype(np.int64)


def derive_12_leads(ecg_8leads: np.ndarray) -> np.ndarray:
    I = ecg_8leads[0, :]
    II = ecg_8leads[1, :]
    V1_V6 = ecg_8leads[2:8, :]

    III = II - I
    aVR = -0.5 * (I + II)
    aVL = I - 0.5 * II
    aVF = II - 0.5 * I

    return np.vstack([I, II, III, aVR, aVL, aVF, V1_V6])


def plot_ecg_clean(ecg_12leads: np.ndarray, sample_rate: int = 500):
    if not ECG_PLOT_AVAILABLE:
        raise ImportError("ecg-plot library required. Install with: pip install ecg-plot")

    ecg_mv = ecg_12leads / 1000.0

    ecg_plot.plot(
        ecg_mv,
        sample_rate=sample_rate,
        title='',
        show_lead_name=False,
        show_grid=False,
        show_separate_line=False,
        columns=1
    )

    ax = plt.gca()
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(axis='both', which='both', length=0)


def plot_ecg_with_leads(ecg_12leads: np.ndarray, sample_rate: int = 500):
    if not ECG_PLOT_AVAILABLE:
        raise ImportError("ecg-plot library required. Install with: pip install ecg-plot")

    ecg_mv = ecg_12leads / 1000.0

    ecg_plot.plot(
        ecg_mv,
        sample_rate=sample_rate,
        title='',
        show_lead_name=True,
        show_grid=False,
        show_separate_line=True,
        columns=1
    )

    ax = plt.gca()
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(axis='both', which='both', length=0)


def plot_ecg_full(ecg_12leads: np.ndarray, sample_rate: int = 500, title: str = ''):
    if not ECG_PLOT_AVAILABLE:
        raise ImportError("ecg-plot library required. Install with: pip install ecg-plot")

    ecg_mv = ecg_12leads / 1000.0

    ecg_plot.plot(
        ecg_mv,
        sample_rate=sample_rate,
        title=title,
        show_lead_name=True,
        show_grid=True,
        show_separate_line=True,
        columns=1
    )


def extract_file_id(filename: str) -> str:
    parts = filename.replace('.dat', '').split('_')
    if len(parts) >= 2:
        return parts[1]
    return filename.replace('.dat', '')


def convert_single_file(
    dat_path: str,
    output_path: str,
    style: str = 'clean',
    dpi: int = 150,
    highpass_cutoff: float = 0.05,
) -> None:
    ecg_8leads = read_dat(dat_path)
    ecg_12leads = derive_12_leads(ecg_8leads)
    ecg_12leads = highpass_filter(ecg_12leads, cutoff=highpass_cutoff, fs=500)

    if style == 'clean':
        plot_ecg_clean(ecg_12leads)
    elif style == 'with_leads':
        plot_ecg_with_leads(ecg_12leads)
    elif style == 'full':
        plot_ecg_full(ecg_12leads)
    else:
        raise ValueError(f"Unsupported style: {style}. Use 'clean', 'with_leads', or 'full'.")

    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()


def batch_convert(
    input_dir: str,
    output_dir: str,
    style: str = 'clean',
    dpi: int = 150,
    naming: str = 'id'
) -> Tuple[int, int, List[Tuple[str, str]]]:
    os.makedirs(output_dir, exist_ok=True)

    dat_files = [f for f in os.listdir(input_dir) if f.endswith('.dat')]

    if not dat_files:
        print(f"No DAT files found in {input_dir}")
        return 0, 0, []

    print(f"Found {len(dat_files)} DAT files")
    print(f"Output directory: {output_dir}")
    print(f"Output style: {style}")
    print("=" * 60)

    success_count = 0
    error_count = 0
    error_files = []

    for dat_file in tqdm(dat_files, desc="Converting"):
        try:
            input_path = os.path.join(input_dir, dat_file)

            if naming == 'id':
                file_id = extract_file_id(dat_file)
                output_filename = f"ecg_{file_id}.png"
            else:
                output_filename = dat_file.replace('.dat', '.png')

            output_path = os.path.join(output_dir, output_filename)

            convert_single_file(input_path, output_path, style=style, dpi=dpi)
            success_count += 1

        except Exception as e:
            error_count += 1
            error_files.append((dat_file, str(e)))

    print("=" * 60)
    print(f"Conversion complete!")
    print(f"  Success: {success_count}")
    print(f"  Failed: {error_count}")

    if error_files:
        print("\nFailed files:")
        for fname, err in error_files[:10]:
            print(f"  - {fname}: {err}")
        if len(error_files) > 10:
            print(f"  ... and {len(error_files) - 10} more")

    return success_count, error_count, error_files


def main():
    import argparse

    parser = argparse.ArgumentParser()

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('-i', '--input', type=str)
    input_group.add_argument('-d', '--dir', type=str)

    parser.add_argument('-o', '--output', type=str, required=True)

    parser.add_argument('-s', '--style', type=str, default='clean',
                        choices=['clean', 'with_leads', 'full'])

    parser.add_argument('--dpi', type=int, default=150)
    parser.add_argument('-n', '--naming', type=str, default='id',
                        choices=['id', 'original'])

    args = parser.parse_args()

    if args.input:
        print(f"Converting: {args.input}")
        convert_single_file(args.input, args.output, style=args.style, dpi=args.dpi)
        print(f"Saved to: {args.output}")
    else:
        batch_convert(args.dir, args.output, style=args.style, dpi=args.dpi, naming=args.naming)


if __name__ == "__main__":
    main()
