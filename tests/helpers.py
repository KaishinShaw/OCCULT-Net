
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image


def make_synthetic_png(path: str, size: int = 64, seed: int | None = None):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def make_synthetic_signal(path: str, n_leads: int = 12, n_samples: int = 5000,
                          seed: int | None = None):
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal((n_leads, n_samples)).astype(np.float32)
    np.save(path, signal)


def make_synthetic_metadata(
    n: int = 10,
    image_dir: str = "data/images_clean",
    signal_dir: str = "data/signal",
    pos_ratio: float = 0.4,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_pos = int(n * pos_ratio)
    labels = [1] * n_pos + [0] * (n - n_pos)
    rng.shuffle(labels)

    return pd.DataFrame({
        "ecg_id": [f"ecg_{i:04d}" for i in range(n)],
        "ecg_id_alt": [f"ecg_ALT{i:04d}" for i in range(n)],
        "mrn": [f"MRN{i:06d}" for i in range(n)],
        "label": labels,
        "age": rng.uniform(30, 90, n).astype(float),
        "gender": rng.integers(0, 2, n).tolist(),
        "original_filename": [f"patient_{i}" for i in range(n)],
        "signal_path": [f"{signal_dir}/ecg_{i:04d}.npy" for i in range(n)],
        "image_clean_path": [f"{image_dir}/ecg_{i:04d}.png" for i in range(n)],
        "image_with_leads_path": [f"{image_dir}/ecg_{i:04d}.png" for i in range(n)],
        "image_full_path": [f"{image_dir}/ecg_{i:04d}.png" for i in range(n)],
    })


def create_synthetic_dataset(
    tmp_path: Path,
    n: int = 10,
    image_size: int = 64,
    views: list = None,
    seed: int = 42,
):
    if views is None:
        views = ["clean", "with_leads", "full"]

    data_dir = tmp_path / "data"
    signal_dir = data_dir / "signal"
    signal_dir.mkdir(parents=True, exist_ok=True)

    image_dirs = {}
    for view in views:
        d = data_dir / f"images_{view}"
        d.mkdir(parents=True, exist_ok=True)
        image_dirs[view] = str(d)

    df = make_synthetic_metadata(
        n=n,
        image_dir=str(data_dir / "images_clean"),
        signal_dir=str(signal_dir),
        seed=seed,
    )

    for view in views:
        col = f"image_{view}_path"
        df[col] = [f"{image_dirs[view]}/ecg_{i:04d}.png" for i in range(n)]

    df["signal_path"] = [f"{signal_dir}/ecg_{i:04d}.npy" for i in range(n)]

    for i in range(n):
        ecg_id = f"ecg_{i:04d}"
        make_synthetic_signal(str(signal_dir / f"{ecg_id}.npy"), seed=seed * 1000 + i)
        for v, view in enumerate(views):
            make_synthetic_png(str(Path(image_dirs[view]) / f"{ecg_id}.png"),
                               image_size, seed=seed * 1000 + i * 10 + v + 500000)

    return df, data_dir
