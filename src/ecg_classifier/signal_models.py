
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F



class LeadGate(nn.Module):

    def __init__(self, n_leads: int = 12, gate_mode: str = "softmax12"):
        super().__init__()
        self.n_leads = n_leads
        self.gate_mode = gate_mode
        n_features = n_leads * 3
        self.fc = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, n_leads),
        )

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1) + 1e-8)
        p2p = x.max(dim=-1).values - x.min(dim=-1).values
        abs_mean = torch.mean(torch.abs(x), dim=-1)
        return torch.cat([rms, p2p, abs_mean], dim=-1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self._extract_features(x)
        logits = self.fc(features)

        if self.gate_mode == "softmax12":
            weights = F.softmax(logits, dim=-1) * self.n_leads
        elif self.gate_mode == "sigmoid2x":
            weights = torch.sigmoid(logits) * 2.0
        else:
            raise ValueError(f"Unknown gate_mode: {self.gate_mode}")

        weighted_signal = weights.unsqueeze(-1) * x
        return weighted_signal, weights



class ResNet1DBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 7, stride: int = 1, norm_type: str = "batch"):
        super().__init__()
        padding = kernel_size // 2
        norm_cls = (lambda c: nn.BatchNorm1d(c)) if norm_type == "batch" else (
            lambda c: nn.GroupNorm(min(32, c), c))

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               stride=stride, padding=padding, bias=False)
        self.norm1 = norm_cls(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               stride=1, padding=padding, bias=False)
        self.norm2 = norm_cls(out_channels)

        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                norm_cls(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(out + residual)


class ResNet1DBackbone(nn.Module):

    def __init__(self, in_channels: int = 12, layers: Optional[List[int]] = None,
                 base_channels: int = 64, kernel_size: int = 7, norm_type: str = "batch"):
        super().__init__()
        if layers is None:
            layers = [2, 2, 2, 2]

        norm_cls = (lambda c: nn.BatchNorm1d(c)) if norm_type == "batch" else (
            lambda c: nn.GroupNorm(min(32, c), c))

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=15,
                      stride=2, padding=7, bias=False),
            norm_cls(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        channels = [base_channels * (2 ** i) for i in range(4)]
        self.stages = nn.ModuleList()
        in_ch = base_channels
        for stage_idx, (n_blocks, out_ch) in enumerate(zip(layers, channels)):
            blocks = []
            for block_idx in range(n_blocks):
                stride = 2 if (block_idx == 0 and stage_idx > 0) else 1
                blocks.append(ResNet1DBlock(in_ch, out_ch, kernel_size, stride, norm_type))
                in_ch = out_ch
            self.stages.append(nn.Sequential(*blocks))

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.feature_dim = channels[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.gap(x)
        return x.squeeze(-1)


def resnet1d18(in_channels: int = 12, **kwargs) -> ResNet1DBackbone:
    return ResNet1DBackbone(in_channels=in_channels, layers=[2, 2, 2, 2], **kwargs)


def resnet1d34(in_channels: int = 12, **kwargs) -> ResNet1DBackbone:
    return ResNet1DBackbone(in_channels=in_channels, layers=[3, 4, 6, 3], **kwargs)



class SignalEncoder(nn.Module):

    def __init__(self, backbone_name: str = "resnet1d18",
                 use_lead_gate: bool = True, gate_mode: str = "softmax12",
                 dropout: float = 0.3):
        super().__init__()
        self.use_lead_gate = use_lead_gate

        if use_lead_gate:
            self.lead_gate = LeadGate(n_leads=12, gate_mode=gate_mode)

        if backbone_name == "resnet1d18":
            self.backbone = resnet1d18()
        elif backbone_name == "resnet1d34":
            self.backbone = resnet1d34()
        else:
            raise ValueError(f"Unknown signal backbone: {backbone_name}")

        self.feature_dim = self.backbone.feature_dim
        self.dropout = nn.Dropout(dropout)
        self.aux_head = nn.Linear(self.feature_dim, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        lead_weights = None
        if self.use_lead_gate:
            x, lead_weights = self.lead_gate(x)

        features = self.backbone(x)
        aux_logit = self.aux_head(self.dropout(features))

        result = {"embedding": features, "aux_logit": aux_logit}
        if lead_weights is not None:
            result["lead_weights"] = lead_weights
        return result
