
import pytest
import torch
from torch.utils.data import DataLoader

from tests.helpers import create_synthetic_dataset
from ecg_classifier.multimodal_dataset import (
    ECGMultiModalDataset, multimodal_collate_fn, get_image_transforms,
)


class TestECGMultiModalDataset:
    def test_sample_keys(self, tmp_path):
        df, data_dir = create_synthetic_dataset(tmp_path, n=5)
        ds = ECGMultiModalDataset(
            df, image_views=["clean"], use_signal=True,
            meta_features=["age", "gender"], root_dir=str(tmp_path),
        )
        sample = ds[0]
        assert "sample_id" in sample
        assert "label" in sample
        assert "views" in sample
        assert "signal" in sample
        assert "meta" in sample

    def test_image_shape(self, tmp_path):
        df, data_dir = create_synthetic_dataset(tmp_path, n=5, image_size=64)
        ds = ECGMultiModalDataset(
            df, image_views=["clean"], use_signal=False,
            image_size=32, root_dir=str(tmp_path),
        )
        sample = ds[0]
        assert sample["views"]["clean"].shape == (3, 32, 32)

    def test_signal_shape(self, tmp_path):
        df, data_dir = create_synthetic_dataset(tmp_path, n=5)
        ds = ECGMultiModalDataset(
            df, image_views=[], use_signal=True, root_dir=str(tmp_path),
        )
        sample = ds[0]
        assert sample["signal"].shape == (12, 5000)

    def test_meta_features(self, tmp_path):
        df, data_dir = create_synthetic_dataset(tmp_path, n=5)
        ds = ECGMultiModalDataset(
            df, image_views=[], use_signal=False,
            meta_features=["age", "gender"], root_dir=str(tmp_path),
        )
        sample = ds[0]
        assert "age" in sample["meta"]
        assert "gender" in sample["meta"]
        assert sample["meta"]["age"].dtype == torch.float32

    def test_no_signal_when_disabled(self, tmp_path):
        df, data_dir = create_synthetic_dataset(tmp_path, n=5)
        ds = ECGMultiModalDataset(
            df, image_views=["clean"], use_signal=False, root_dir=str(tmp_path),
        )
        sample = ds[0]
        assert sample["signal"] is None

    def test_augmentation_changes_image(self, tmp_path):
        df, data_dir = create_synthetic_dataset(tmp_path, n=5, image_size=64)
        ds = ECGMultiModalDataset(
            df, image_views=["clean"], use_signal=False,
            aug_strategy="medium", is_train=True, image_size=32,
            root_dir=str(tmp_path),
        )
        torch.manual_seed(0)
        draws = [ds[0]["views"]["clean"] for _ in range(5)]
        assert all(d.shape == draws[0].shape for d in draws)
        assert any(not torch.allclose(draws[0], d) for d in draws[1:])


class TestCollate:
    def test_collate_basic(self, tmp_path):
        df, data_dir = create_synthetic_dataset(tmp_path, n=4)
        ds = ECGMultiModalDataset(
            df, image_views=["clean"], use_signal=True,
            meta_features=["age", "gender"], image_size=32,
            root_dir=str(tmp_path),
        )
        loader = DataLoader(ds, batch_size=2, collate_fn=multimodal_collate_fn)
        batch = next(iter(loader))
        assert batch["label"].shape == (2,)
        assert batch["views"]["clean"].shape[0] == 2
        assert batch["signal"].shape == (2, 12, 5000)
        assert batch["meta"]["age"].shape == (2,)


class TestImageTransforms:
    def test_none_strategy(self):
        t = get_image_transforms(224, "none", is_train=True)
        assert t is not None

    def test_medium_strategy(self):
        t = get_image_transforms(224, "medium", is_train=True)
        assert t is not None

    def test_eval_ignores_aug(self):
        import torchvision.transforms as T
        t = get_image_transforms(224, "medium", is_train=False)
        aug_types = (T.RandomResizedCrop, T.RandomRotation, T.ColorJitter,
                     T.RandomAffine, T.GaussianBlur)
        assert not any(isinstance(x, aug_types) for x in t.transforms)
