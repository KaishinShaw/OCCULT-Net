
import pytest
import torch

from ecg_classifier.losses import CombinedLoss, pairwise_auc_loss


class TestCombinedLoss:
    def _make_output(self, B=4, seed=0):
        torch.manual_seed(seed)
        return {
            "logit": torch.randn(B, 1, requires_grad=True),
            "aux_logits": {
                "signal": torch.randn(B, 1, requires_grad=True),
                "view_clean": torch.randn(B, 1, requires_grad=True),
            },
        }

    def test_basic(self):
        loss_fn = CombinedLoss(pos_weight=1.2, aux_loss_weight=0.3)
        labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
        out = self._make_output(4)
        result = loss_fn(out, labels)
        assert "total" in result
        assert "main" in result
        assert "aux" in result
        assert result["total"].requires_grad

    def test_backward(self):
        loss_fn = CombinedLoss()
        labels = torch.tensor([0.0, 1.0])
        out = {
            "logit": torch.randn(2, 1, requires_grad=True),
            "aux_logits": {"sig": torch.randn(2, 1, requires_grad=True)},
        }
        result = loss_fn(out, labels)
        result["total"].backward()
        assert out["logit"].grad is not None

    def test_label_smoothing(self):
        loss_no_smooth = CombinedLoss(label_smoothing=0.0)
        loss_smooth = CombinedLoss(label_smoothing=0.1)
        labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
        out = self._make_output(4)
        r1 = loss_no_smooth(out, labels)
        r2 = loss_smooth(out, labels)
        assert not torch.allclose(r1["total"], r2["total"])

    def test_with_ranking(self):
        labels = torch.tensor([1.0, 1.0, 0.0, 0.0])
        out = {
            "logit": torch.tensor([[-2.0], [-3.0], [1.0], [2.0]], requires_grad=True),
            "aux_logits": {"signal": torch.zeros(4, 1, requires_grad=True)},
        }
        base = CombinedLoss(aux_loss_weight=0.3, ranking_loss_weight=0.0)(out, labels)
        ranked = CombinedLoss(aux_loss_weight=0.3, ranking_loss_weight=0.5)(out, labels)
        assert ranked["rank"].item() > 0
        expected = base["total"] + 0.5 * ranked["rank"]
        assert torch.allclose(ranked["total"], expected, atol=1e-5)


class TestPairwiseAUCLoss:
    def test_perfect_ranking(self):
        logits = torch.tensor([2.0, 3.0, -1.0, -2.0])
        labels = torch.tensor([1.0, 1.0, 0.0, 0.0])
        loss = pairwise_auc_loss(logits, labels)
        assert loss.item() == 0.0

    def test_bad_ranking(self):
        logits = torch.tensor([-2.0, -3.0, 1.0, 2.0])
        labels = torch.tensor([1.0, 1.0, 0.0, 0.0])
        loss = pairwise_auc_loss(logits, labels)
        assert loss.item() > 0

    def test_no_positives(self):
        logits = torch.tensor([1.0, 2.0])
        labels = torch.tensor([0.0, 0.0])
        loss = pairwise_auc_loss(logits, labels)
        assert loss.item() == 0.0
