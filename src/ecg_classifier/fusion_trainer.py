
import warnings
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from .config import MultimodalTrainingConfig
from .fusion_models import MultimodalFusionModel
from .losses import CombinedLoss
from .multimodal_dataset import ECGMultiModalDataset, multimodal_collate_fn


def _seed_worker(worker_id):
    import random as _random
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    _random.seed(worker_seed)


class FusionTrainer:

    def __init__(self, config: MultimodalTrainingConfig):
        self.config = config
        self._setup_seeds()
        self._load_metadata()

    def _setup_seeds(self):
        import random as _random
        seed = self.config.random_state
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        _random.seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

    def _load_metadata(self):
        self.df = pd.read_parquet(self.config.data_path)
        print(f"Loaded {len(self.df)} samples")
        print(f"  Label distribution: {self.df['label'].value_counts().to_dict()}")

    def create_dataloaders(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame,
    ) -> Tuple[DataLoader, DataLoader]:
        train_ds = ECGMultiModalDataset(
            train_df,
            image_views=self.config.image_views,
            use_signal=self.config.use_signal,
            meta_features=self.config.meta_features,
            image_size=self.config.image_size,
            aug_strategy=self.config.aug_strategy,
            is_train=True,
            age_mean=self.config.age_mean, age_std=self.config.age_std,
            root_dir=".",
        )
        test_ds = ECGMultiModalDataset(
            test_df,
            image_views=self.config.image_views,
            use_signal=self.config.use_signal,
            meta_features=self.config.meta_features,
            image_size=self.config.image_size,
            aug_strategy="none",
            is_train=False,
            age_mean=self.config.age_mean, age_std=self.config.age_std,
            root_dir=".",
        )

        g = torch.Generator()
        g.manual_seed(self.config.random_state)

        sampler = None
        shuffle = True
        if self.config.use_weighted_sampler:
            if abs(float(self.config.pos_weight) - 1.0) > 1e-6:
                warnings.warn(
                    f"use_weighted_sampler=True together with pos_weight="
                    f"{self.config.pos_weight} double-corrects class imbalance and "
                    f"miscalibrates probabilities. Use only one (set pos_weight=1.0 "
                    f"or use_weighted_sampler=False).",
                    RuntimeWarning,
                )
            labels = train_df["label"].values
            class_counts = np.bincount(labels)
            weights = 1.0 / class_counts[labels]
            sampler = WeightedRandomSampler(weights, len(weights), replacement=True,
                                            generator=g)
            shuffle = False

        train_loader = DataLoader(
            train_ds, batch_size=self.config.batch_size,
            shuffle=shuffle, sampler=sampler,
            num_workers=self.config.n_workers, pin_memory=True,
            drop_last=True, collate_fn=multimodal_collate_fn,
            worker_init_fn=_seed_worker, generator=g,
        )
        test_loader = DataLoader(
            test_ds, batch_size=self.config.batch_size,
            shuffle=False, num_workers=self.config.n_workers,
            pin_memory=True, collate_fn=multimodal_collate_fn,
        )
        return train_loader, test_loader

    def create_model(self) -> MultimodalFusionModel:
        return MultimodalFusionModel(
            image_views=self.config.image_views,
            use_signal=self.config.use_signal,
            meta_features=self.config.meta_features,
            image_backbone=self.config.image_backbone,
            signal_backbone=self.config.signal_backbone,
            use_lead_gate=self.config.use_lead_gate,
            gate_mode=self.config.gate_mode,
            share_image_backbone=self.config.share_image_backbone,
            pretrained=True,
            fusion_hidden_dim=self.config.fusion_hidden_dim,
            dropout=self.config.dropout,
        )

    @staticmethod
    def _move_batch_to_device(batch: Dict, device: torch.device) -> Dict:
        batch["label"] = batch["label"].to(device)
        for k, v in batch["views"].items():
            if v is not None:
                batch["views"][k] = v.to(device)
        if batch["signal"] is not None:
            batch["signal"] = batch["signal"].to(device)
        for k, v in batch["meta"].items():
            batch["meta"][k] = v.to(device)
        return batch

    @torch.no_grad()
    def evaluate(
        self, dataloader: DataLoader, model: nn.Module,
        criterion: CombinedLoss, device: torch.device,
    ) -> Tuple[float, float, float, pd.DataFrame]:
        model.eval()
        all_probs = []
        all_labels = []
        all_ids = []
        total_loss = 0.0
        n_samples = 0

        for batch in dataloader:
            batch = self._move_batch_to_device(batch, device)
            with torch.cuda.amp.autocast():
                output = model(batch)
                loss_dict = criterion(output, batch["label"])

            probs = torch.sigmoid(output["logit"].squeeze(-1)).cpu().numpy()
            labels = batch["label"].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels)
            all_ids.extend(batch["sample_id"])
            total_loss += loss_dict["total"].item() * len(labels)
            n_samples += len(labels)

        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)

        if len(np.unique(all_labels)) < 2:
            auroc, aupr = 0.5, 0.5
        else:
            auroc = roc_auc_score(all_labels, all_probs)
            aupr = average_precision_score(all_labels, all_probs)
        avg_loss = total_loss / max(n_samples, 1)

        df_pred = pd.DataFrame({
            "ecg_id": all_ids,
            "label": all_labels,
            "prob": all_probs,
        })

        return auroc, aupr, avg_loss, df_pred

    @staticmethod
    def load_pretrained(model: nn.Module, checkpoint_path: str):
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        print(f"Loaded pretrained weights from: {checkpoint_path}")
