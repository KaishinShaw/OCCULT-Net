
import pytest
import torch

from ecg_classifier.signal_models import (
    LeadGate, ResNet1DBackbone, SignalEncoder, resnet1d18, resnet1d34,
)


class TestLeadGate:
    def test_output_shapes(self):
        gate = LeadGate(n_leads=12, gate_mode="softmax12")
        x = torch.randn(2, 12, 5000)
        weighted, weights = gate(x)
        assert weighted.shape == (2, 12, 5000)
        assert weights.shape == (2, 12)

    def test_softmax_sums_to_12(self):
        gate = LeadGate(n_leads=12, gate_mode="softmax12")
        x = torch.randn(4, 12, 5000)
        _, weights = gate(x)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.tensor(12.0).expand(4), atol=1e-5)

    def test_sigmoid_mode(self):
        gate = LeadGate(n_leads=12, gate_mode="sigmoid2x")
        x = torch.randn(2, 12, 5000)
        _, weights = gate(x)
        assert (weights >= 0).all() and (weights <= 2.0).all()


class TestResNet1DBackbone:
    def test_resnet1d18_shape(self):
        model = resnet1d18()
        x = torch.randn(2, 12, 5000)
        out = model(x)
        assert out.shape == (2, 512)

    def test_resnet1d34_shape(self):
        model = resnet1d34()
        x = torch.randn(2, 12, 5000)
        out = model(x)
        assert out.shape == (2, 512)

    def test_feature_dim(self):
        model = resnet1d18()
        assert model.feature_dim == 512


class TestSignalEncoder:
    def test_output_keys(self):
        enc = SignalEncoder(backbone_name="resnet1d18", use_lead_gate=True)
        x = torch.randn(2, 12, 5000)
        out = enc(x)
        assert "embedding" in out
        assert "aux_logit" in out
        assert "lead_weights" in out

    def test_output_shapes(self):
        enc = SignalEncoder(backbone_name="resnet1d18")
        x = torch.randn(2, 12, 5000)
        out = enc(x)
        assert out["embedding"].shape == (2, 512)
        assert out["aux_logit"].shape == (2, 1)

    def test_no_lead_gate(self):
        enc = SignalEncoder(backbone_name="resnet1d18", use_lead_gate=False)
        x = torch.randn(2, 12, 5000)
        out = enc(x)
        assert "lead_weights" not in out

    def test_gradient_flows(self):
        enc = SignalEncoder(backbone_name="resnet1d18")
        x = torch.randn(2, 12, 5000, requires_grad=True)
        out = enc(x)
        out["aux_logit"].sum().backward()
        assert x.grad is not None
