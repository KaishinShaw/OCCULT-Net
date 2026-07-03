
from typing import Dict, Optional

import torch
import torch.nn as nn


class CombinedLoss(nn.Module):

    def __init__(
        self,
        pos_weight: float = 1.0,
        aux_loss_weight: float = 0.3,
        ranking_loss_weight: float = 0.0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.register_buffer("_pos_weight", torch.tensor([pos_weight], dtype=torch.float32))
        self.aux_weight = aux_loss_weight
        self.ranking_weight = ranking_loss_weight
        self.label_smoothing = label_smoothing

    def _get_bce(self):
        return nn.BCEWithLogitsLoss(pos_weight=self._pos_weight)

    def _smooth_labels(self, labels: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing > 0:
            return labels * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        return labels

    def forward(
        self,
        model_output: Dict[str, torch.Tensor],
        labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        smooth_labels = self._smooth_labels(labels)
        bce = self._get_bce()

        main_logit = model_output["logit"].squeeze(-1)
        main_loss = bce(main_logit, smooth_labels)

        aux_loss = torch.tensor(0.0, device=labels.device)
        aux_count = 0
        for name, aux_logit in model_output.get("aux_logits", {}).items():
            aux_loss = aux_loss + bce(aux_logit.squeeze(-1), smooth_labels)
            aux_count += 1
        if aux_count > 0:
            aux_loss = aux_loss / aux_count

        rank_loss = torch.tensor(0.0, device=labels.device)
        if self.ranking_weight > 0:
            rank_loss = pairwise_auc_loss(main_logit, labels)

        total = main_loss + self.aux_weight * aux_loss + self.ranking_weight * rank_loss

        return {
            "total": total,
            "main": main_loss.detach(),
            "aux": aux_loss.detach(),
            "rank": rank_loss.detach(),
        }


def pairwise_auc_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    pos_mask = labels == 1
    neg_mask = labels == 0

    if not pos_mask.any() or not neg_mask.any():
        return torch.tensor(0.0, device=logits.device)

    pos_logits = logits[pos_mask]
    neg_logits = logits[neg_mask]

    diff = pos_logits.unsqueeze(1) - neg_logits.unsqueeze(0)
    return torch.mean(torch.clamp(1.0 - diff, min=0))
