
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


def get_image_transforms(image_size: int, aug_strategy: str = "none", is_train: bool = False):
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    if not is_train or aug_strategy == "none":
        return T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            normalize,
        ])

    if aug_strategy == "light":
        return T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
            T.RandomRotation(3),
            T.ColorJitter(brightness=0.1, contrast=0.1),
            T.ToTensor(),
            normalize,
        ])

    if aug_strategy == "medium":
        return T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            T.RandomRotation(5),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.05),
            T.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            T.ToTensor(),
            normalize,
        ])

    raise ValueError(f"Unknown aug_strategy: {aug_strategy}")


def augment_signal(signal: np.ndarray) -> np.ndarray:
    shift = np.random.randint(-250, 251)
    signal = np.roll(signal, shift, axis=-1)

    scale = np.random.uniform(0.9, 1.1)
    signal = signal * scale

    noise = np.random.randn(*signal.shape).astype(np.float32) * 0.01
    signal = signal + noise

    return signal


class ECGMultiModalDataset(Dataset):

    def __init__(
        self,
        df: pd.DataFrame,
        image_views: List[str] = None,
        use_signal: bool = True,
        meta_features: List[str] = None,
        image_size: int = 224,
        aug_strategy: str = "none",
        is_train: bool = False,
        age_mean: float = 64.0,
        age_std: float = 12.2,
        root_dir: str = ".",
    ):
        if image_views is None:
            image_views = ["clean"]
        if meta_features is None:
            meta_features = []

        self.df = df.reset_index(drop=True)
        self.image_views = image_views
        self.use_signal = use_signal
        self.meta_features = meta_features
        self.is_train = is_train
        self.age_mean = age_mean
        self.age_std = age_std
        self.root_dir = Path(root_dir)

        self.image_transform = get_image_transforms(image_size, aug_strategy, is_train)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Dict:
        row = self.df.iloc[index]
        ecg_id = row["ecg_id"]
        label = torch.tensor(row["label"], dtype=torch.float32)

        views = {}
        for view in self.image_views:
            col = f"image_{view}_path"
            if col in row and pd.notna(row[col]):
                img_path = self.root_dir / row[col]
                try:
                    img = Image.open(str(img_path)).convert("RGB")
                    views[view] = self.image_transform(img)
                except Exception:
                    views[view] = None
            else:
                views[view] = None

        signal = None
        if self.use_signal and "signal_path" in row and pd.notna(row["signal_path"]):
            sig_path = self.root_dir / row["signal_path"]
            try:
                sig = np.load(str(sig_path)).astype(np.float32)
                if self.is_train:
                    sig = augment_signal(sig)
                signal = torch.from_numpy(sig)
            except Exception:
                signal = None

        meta = {}
        if "age" in self.meta_features and "age" in row and pd.notna(row["age"]):
            age_val = (float(row["age"]) - self.age_mean) / (self.age_std + 1e-8)
            meta["age"] = torch.tensor(age_val, dtype=torch.float32)
        if "gender" in self.meta_features and "gender" in row and pd.notna(row["gender"]):
            meta["gender"] = torch.tensor(float(row["gender"]), dtype=torch.float32)

        return {
            "sample_id": ecg_id,
            "label": label,
            "views": views,
            "signal": signal,
            "meta": meta,
        }


def _stack_with_zero_fill(items: List[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
    ref = next((x for x in items if x is not None), None)
    if ref is None:
        return None
    filled = [x if x is not None else torch.zeros_like(ref) for x in items]
    return torch.stack(filled)


def multimodal_collate_fn(samples: List[Dict]) -> Dict:
    batch = {
        "sample_id": [s["sample_id"] for s in samples],
        "label": torch.stack([s["label"] for s in samples]),
        "views": {},
        "signal": None,
        "meta": {},
    }

    if samples[0]["views"]:
        for view_name in samples[0]["views"]:
            stacked = _stack_with_zero_fill([s["views"].get(view_name) for s in samples])
            if stacked is not None:
                batch["views"][view_name] = stacked

    stacked_signal = _stack_with_zero_fill([s["signal"] for s in samples])
    if stacked_signal is not None:
        batch["signal"] = stacked_signal

    meta_keys = set()
    for s in samples:
        meta_keys.update(s["meta"].keys())
    for key in sorted(meta_keys):
        vals = [s["meta"][key] if key in s["meta"]
                else torch.tensor(0.0, dtype=torch.float32) for s in samples]
        batch["meta"][key] = torch.stack(vals)

    return batch
