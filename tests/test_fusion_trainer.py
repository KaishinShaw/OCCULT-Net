
import numpy as np
import torch

from ecg_classifier.config import MultimodalTrainingConfig
from ecg_classifier.fusion_trainer import FusionTrainer
from ecg_classifier.fusion_models import MultimodalFusionModel
from ecg_classifier.losses import CombinedLoss
from tests.helpers import create_synthetic_dataset


class TestFusionTrainerComponents:
    def _config(self, tmp_path):
        df, _ = create_synthetic_dataset(tmp_path, n=20, image_size=32)
        metadata_path = tmp_path / "metadata_v2.parquet"
        df.to_parquet(str(metadata_path))
        config = MultimodalTrainingConfig(
            data_path=str(metadata_path),
            image_views=["clean"],
            use_signal=True,
            meta_features=["age", "gender"],
            image_backbone="resnet18",
            signal_backbone="resnet1d18",
            share_image_backbone=True,
            image_size=32,
            batch_size=4,
            n_workers=0,
            output_dir=str(tmp_path / "outputs"),
            aug_strategy="none",
            use_weighted_sampler=False,
            random_state=42,
        )
        return df, config

    def _model(self, config):
        return MultimodalFusionModel(
            image_views=config.image_views,
            use_signal=config.use_signal,
            meta_features=config.meta_features,
            image_backbone=config.image_backbone,
            signal_backbone=config.signal_backbone,
            share_image_backbone=config.share_image_backbone,
            pretrained=False,
            fusion_hidden_dim=config.fusion_hidden_dim,
            dropout=config.dropout,
        )

    def test_forward_backward_and_evaluate(self, tmp_path):
        df, config = self._config(tmp_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        trainer = FusionTrainer(config)
        model = self._model(config).to(device)
        train_loader, eval_loader = trainer.create_dataloaders(df, df)
        criterion = CombinedLoss().to(device)

        model.train()
        batch = trainer._move_batch_to_device(next(iter(train_loader)), device)
        loss = criterion(model(batch), batch["label"])["total"]
        loss.backward()
        assert torch.isfinite(loss)
        assert any(p.grad is not None for p in model.parameters())

        auroc, aupr, vloss, preds = trainer.evaluate(eval_loader, model, criterion, device)
        assert np.isfinite(auroc) and 0.0 <= auroc <= 1.0
        assert np.isfinite(aupr) and 0.0 <= aupr <= 1.0
        assert {"ecg_id", "label", "prob"}.issubset(preds.columns)
        assert len(preds) == len(df)
        assert ((preds["prob"] >= 0) & (preds["prob"] <= 1)).all()

    def test_no_embedded_training_loop(self):
        assert not hasattr(FusionTrainer, "train")
