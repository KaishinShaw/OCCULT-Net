
import pytest
import torch

from ecg_classifier.fusion_models import MetaMLP, MultimodalFusionModel


class TestMetaMLP:
    def test_output_shape(self):
        mlp = MetaMLP(input_dim=2, hidden_dim=32, output_dim=32)
        feats = torch.randn(4, 2)
        out = mlp(feats)
        assert out.shape == (4, 32)


class TestMultimodalFusionModel:
    def _make_batch(self, B=2, views=None, signal=True, meta=True, img_size=32):
        if views is None:
            views = ["clean"]
        batch = {
            "views": {v: torch.randn(B, 3, img_size, img_size) for v in views},
            "signal": torch.randn(B, 12, 5000) if signal else None,
            "meta": {
                "age": torch.randn(B),
                "gender": torch.randint(0, 2, (B,)).float(),
            } if meta else {},
        }
        return batch

    def test_meta_missing_does_not_crash(self):
        from ecg_classifier.multimodal_dataset import multimodal_collate_fn
        model = MultimodalFusionModel(
            image_views=[], use_signal=True, meta_features=["age", "gender"],
            pretrained=False, fusion_hidden_dim=32,
        )
        samples = [
            {"sample_id": "a", "label": torch.tensor(1.0), "views": {},
             "signal": torch.randn(12, 5000),
             "meta": {"age": torch.tensor(0.5), "gender": torch.tensor(1.0)}},
            {"sample_id": "b", "label": torch.tensor(0.0), "views": {},
             "signal": torch.randn(12, 5000),
             "meta": {"age": torch.tensor(-0.3)}},
        ]
        batch = multimodal_collate_fn(samples)
        out = model(batch)
        assert out["logit"].shape == (2, 1)
        assert torch.isfinite(out["logit"]).all()

    def test_full_fusion(self):
        model = MultimodalFusionModel(
            image_views=["clean", "full"],
            use_signal=True,
            meta_features=["age", "gender"],
            image_backbone="resnet50",
            pretrained=False,
            fusion_hidden_dim=64,
        )
        batch = self._make_batch(B=2, views=["clean", "full"], signal=True, meta=True)
        out = model(batch)
        assert out["logit"].shape == (2, 1)
        assert "signal" in out["aux_logits"]
        assert "view_clean" in out["aux_logits"]
        assert "view_full" in out["aux_logits"]

    def test_image_only(self):
        model = MultimodalFusionModel(
            image_views=["clean"],
            use_signal=False,
            meta_features=[],
            image_backbone="resnet50",
            pretrained=False,
        )
        batch = self._make_batch(B=2, views=["clean"], signal=False, meta=False)
        out = model(batch)
        assert out["logit"].shape == (2, 1)
        assert "signal" not in out["aux_logits"]

    def test_signal_only(self):
        model = MultimodalFusionModel(
            image_views=[],
            use_signal=True,
            meta_features=[],
            image_backbone="resnet50",
            pretrained=False,
        )
        batch = self._make_batch(B=2, views=[], signal=True, meta=False)
        batch["views"] = {}
        out = model(batch)
        assert out["logit"].shape == (2, 1)

    def test_shared_backbone(self):
        model = MultimodalFusionModel(
            image_views=["clean", "with_leads", "full"],
            use_signal=False,
            meta_features=[],
            image_backbone="resnet50",
            pretrained=False,
            share_image_backbone=True,
        )
        assert "shared" in model.image_encoders
        assert len(model.image_encoders) == 1

        batch = self._make_batch(B=2, views=["clean", "with_leads", "full"],
                                 signal=False, meta=False)
        out = model(batch)
        assert out["logit"].shape == (2, 1)
        assert len(out["aux_logits"]) == 3

    def test_gradient_flows(self):
        model = MultimodalFusionModel(
            image_views=["clean"],
            use_signal=True,
            meta_features=["age"],
            image_backbone="resnet50",
            pretrained=False,
        )
        batch = self._make_batch(B=2, views=["clean"], signal=True, meta=True)
        out = model(batch)
        out["logit"].sum().backward()
        assert model.fusion_head[0].weight.grad is not None

    def test_param_groups(self):
        model = MultimodalFusionModel(
            image_views=["clean"],
            use_signal=True,
            meta_features=["age"],
            image_backbone="resnet50",
            pretrained=False,
        )
        groups = model.get_param_groups(lr_head=1e-3, lr_backbone=1e-5)
        assert len(groups) == 2
        assert groups[0]["lr"] == 1e-5
        assert groups[1]["lr"] == 1e-3
