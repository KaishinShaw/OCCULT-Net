
import pytest
import torch

from ecg_classifier.image_encoders import ImageEncoder


class TestImageEncoder:
    def test_efficientnet_b4_shape(self):
        enc = ImageEncoder(backbone_name="efficientnet_b4", pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = enc(x)
        assert out["embedding"].shape == (2, 1792)
        assert out["aux_logit"].shape == (2, 1)

    def test_resnet50_shape(self):
        enc = ImageEncoder(backbone_name="resnet50", pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = enc(x)
        assert out["embedding"].shape == (2, 2048)
        assert out["aux_logit"].shape == (2, 1)

    def test_freeze_unfreeze(self):
        enc = ImageEncoder(backbone_name="resnet50", pretrained=False)
        enc.freeze_backbone()
        for p in enc.backbone.parameters():
            assert not p.requires_grad
        assert enc.aux_head.weight.requires_grad

        enc.unfreeze_backbone()
        for p in enc.backbone.parameters():
            assert p.requires_grad

    def test_param_groups(self):
        enc = ImageEncoder(backbone_name="resnet50", pretrained=False)
        groups = enc.get_param_groups(lr_head=1e-3, lr_backbone=1e-5)
        assert len(groups) == 2
        assert groups[0]["lr"] == 1e-5
        assert groups[1]["lr"] == 1e-3

    def test_gradient_flows(self):
        enc = ImageEncoder(backbone_name="resnet50", pretrained=False)
        x = torch.randn(2, 3, 64, 64, requires_grad=True)
        out = enc(x)
        out["aux_logit"].sum().backward()
        assert x.grad is not None
