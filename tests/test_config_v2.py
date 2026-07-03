
import json
import pytest
from pathlib import Path

from ecg_classifier.config import MultimodalTrainingConfig, TrainingConfig


def test_default_values():
    cfg = MultimodalTrainingConfig()
    assert cfg.image_views == ["clean", "with_leads", "full"]
    assert cfg.use_signal is True
    assert cfg.image_backbone == "efficientnet_b4"
    assert cfg.signal_backbone == "resnet1d18"
    assert cfg.image_size == 224
    assert cfg.batch_size == 8
    assert cfg.ce_loss is False


def test_save_load_roundtrip(tmp_path):
    cfg = MultimodalTrainingConfig(
        image_views=["clean", "full"],
        use_signal=True,
        meta_features=["age", "gender"],
        fusion_hidden_dim=128,
        aux_loss_weight=0.5,
    )
    path = str(tmp_path / "config.json")
    cfg.save(path)
    loaded = MultimodalTrainingConfig.load(path)

    assert loaded.image_views == ["clean", "full"]
    assert loaded.use_signal is True
    assert loaded.meta_features == ["age", "gender"]
    assert loaded.fusion_hidden_dim == 128
    assert loaded.aux_loss_weight == 0.5


def test_backward_compatible_with_v1():
    cfg = TrainingConfig()
    assert cfg.model == "regnet_y_32gf"
    assert cfg.image_size == 448
    assert cfg.ce_loss is True


def test_experiment_dir():
    cfg = MultimodalTrainingConfig(use_signal=True, meta_features=["age"])
    exp_dir = cfg.experiment_dir
    assert "v2_efficientnet_b4_signal_meta" in str(exp_dir)


def test_to_dict_serializable():
    cfg = MultimodalTrainingConfig()
    d = cfg.to_dict()
    json.dumps(d)
