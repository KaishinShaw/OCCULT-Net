
import pytest
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

from ecg_classifier.fusion_models import MultimodalFusionModel
from ecg_classifier.image_encoders import ImageEncoder
from ecg_classifier.multimodal_explainability import (
    MultimodalExplainability, _ImageEncoderForGradCAM, _get_target_layer,
)
from ecg_classifier.multimodal_dataset import ECGMultiModalDataset, multimodal_collate_fn
from tests.helpers import create_synthetic_dataset


class TestImageEncoderWrapper:
    def test_outputs_tensor(self):
        enc = ImageEncoder(backbone_name="resnet18", pretrained=False)
        wrapper = _ImageEncoderForGradCAM(enc)
        x = torch.randn(2, 3, 32, 32)
        out = wrapper(x)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (2, 1)

    def test_gradcam_target_layer_resnet(self):
        enc = ImageEncoder(backbone_name="resnet18", pretrained=False)
        layers = _get_target_layer(enc.backbone, "resnet18")
        assert len(layers) > 0


class TestBranchContributions:
    def test_get_contributions(self, tmp_path):
        df, data_dir = create_synthetic_dataset(tmp_path, n=8, image_size=32)
        model = MultimodalFusionModel(
            image_views=["clean"], use_signal=True, meta_features=["age"],
            image_backbone="resnet18", signal_backbone="resnet1d18",
            pretrained=False, share_image_backbone=True,
        )
        ds = ECGMultiModalDataset(
            df, image_views=["clean"], use_signal=True,
            meta_features=["age"], image_size=32,
            root_dir=str(tmp_path),
        )
        loader = DataLoader(ds, batch_size=4, collate_fn=multimodal_collate_fn)
        device = torch.device("cpu")
        explainer = MultimodalExplainability(model, "resnet18", device)
        contributions = explainer.get_branch_contributions(loader)
        assert "labels" in contributions
        assert "final" in contributions
        assert "signal" in contributions or "view_clean" in contributions


class TestLeadWeights:
    def test_extract_weights(self, tmp_path):
        df, data_dir = create_synthetic_dataset(tmp_path, n=8, image_size=32)
        model = MultimodalFusionModel(
            image_views=[], use_signal=True, meta_features=[],
            image_backbone="resnet18", signal_backbone="resnet1d18",
            pretrained=False,
        )
        ds = ECGMultiModalDataset(
            df, image_views=[], use_signal=True,
            meta_features=[], image_size=32,
            root_dir=str(tmp_path),
        )
        loader = DataLoader(ds, batch_size=4, collate_fn=multimodal_collate_fn)
        device = torch.device("cpu")
        explainer = MultimodalExplainability(model, "resnet18", device)
        lead_data = explainer.get_lead_weights(loader)
        assert lead_data is not None
        assert lead_data["weights"].shape[1] == 12
        assert len(lead_data["labels"]) == len(lead_data["weights"])

    def test_no_lead_weights_without_signal(self, tmp_path):
        df, data_dir = create_synthetic_dataset(tmp_path, n=4, image_size=32)
        model = MultimodalFusionModel(
            image_views=["clean"], use_signal=False, meta_features=[],
            image_backbone="resnet18", pretrained=False,
        )
        ds = ECGMultiModalDataset(
            df, image_views=["clean"], use_signal=False,
            image_size=32, root_dir=str(tmp_path),
        )
        loader = DataLoader(ds, batch_size=4, collate_fn=multimodal_collate_fn)
        explainer = MultimodalExplainability(model, "resnet18", torch.device("cpu"))
        assert explainer.get_lead_weights(loader) is None
