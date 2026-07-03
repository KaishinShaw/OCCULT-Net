
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .signal_models import SignalEncoder
from .image_encoders import ImageEncoder


class MetaMLP(nn.Module):

    def __init__(self, input_dim: int = 2, hidden_dim: int = 32, output_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )
        self.output_dim = output_dim

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.dim() == 1:
            features = features.unsqueeze(0)
        return self.net(features.float())


class MultimodalFusionModel(nn.Module):

    def __init__(
        self,
        image_views: List[str] = None,
        use_signal: bool = True,
        meta_features: List[str] = None,
        image_backbone: str = "efficientnet_b4",
        signal_backbone: str = "resnet1d18",
        use_lead_gate: bool = True,
        gate_mode: str = "softmax12",
        share_image_backbone: bool = True,
        pretrained: bool = True,
        fusion_hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        if image_views is None:
            image_views = ["clean"]
        if meta_features is None:
            meta_features = []

        self.image_views = image_views
        self.use_signal = use_signal
        self.meta_features = meta_features
        self.share_image_backbone = share_image_backbone

        total_dim = 0

        self.signal_encoder = None
        if use_signal:
            self.signal_encoder = SignalEncoder(
                backbone_name=signal_backbone, use_lead_gate=use_lead_gate,
                gate_mode=gate_mode, dropout=dropout
            )
            total_dim += self.signal_encoder.feature_dim

        self.image_encoders = nn.ModuleDict()
        if share_image_backbone and len(image_views) > 0:
            shared = ImageEncoder(
                backbone_name=image_backbone, pretrained=pretrained, dropout=dropout
            )
            self.image_encoders["shared"] = shared
            total_dim += shared.feature_dim * len(image_views)
            self._image_feature_dim = shared.feature_dim
        else:
            for view in image_views:
                enc = ImageEncoder(
                    backbone_name=image_backbone, pretrained=pretrained, dropout=dropout
                )
                self.image_encoders[view] = enc
                total_dim += enc.feature_dim
            self._image_feature_dim = (
                list(self.image_encoders.values())[0].feature_dim if image_views else 0
            )

        self.meta_mlp = None
        self._meta_keys = meta_features
        if meta_features:
            self.meta_mlp = MetaMLP(
                input_dim=len(meta_features), hidden_dim=32, output_dim=32
            )
            total_dim += 32

        self.fusion_head = nn.Sequential(
            nn.Linear(total_dim, fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, 1),
        )
        self.total_dim = total_dim

    def forward(self, batch: Dict) -> Dict[str, torch.Tensor]:
        embeddings = {}
        aux_logits = {}

        if self.use_signal and batch.get("signal") is not None:
            sig_out = self.signal_encoder(batch["signal"])
            embeddings["signal"] = sig_out["embedding"]
            aux_logits["signal"] = sig_out["aux_logit"]

        views = batch.get("views", {})
        if self.share_image_backbone and "shared" in self.image_encoders:
            shared_enc = self.image_encoders["shared"]
            for view_name in self.image_views:
                if view_name in views and views[view_name] is not None:
                    img_out = shared_enc(views[view_name])
                    embeddings[f"view_{view_name}"] = img_out["embedding"]
                    aux_logits[f"view_{view_name}"] = img_out["aux_logit"]
        else:
            for view_name in self.image_views:
                if view_name in views and views[view_name] is not None:
                    enc = self.image_encoders[view_name]
                    img_out = enc(views[view_name])
                    embeddings[f"view_{view_name}"] = img_out["embedding"]
                    aux_logits[f"view_{view_name}"] = img_out["aux_logit"]

        if self.meta_mlp is not None:
            device = self.fusion_head[0].weight.device
            if embeddings:
                bsz = next(iter(embeddings.values())).shape[0]
            else:
                bsz = batch["label"].shape[0]
            meta = batch.get("meta") or {}
            cols = []
            for k in self._meta_keys:
                v = meta.get(k)
                cols.append(v.to(device).float().reshape(-1) if v is not None
                            else torch.zeros(bsz, device=device))
            embeddings["meta"] = self.meta_mlp(torch.stack(cols, dim=-1))

        all_emb = list(embeddings.values())
        if not all_emb:
            raise ValueError("No embeddings produced. Check input data.")

        fused = torch.cat(all_emb, dim=-1)
        logit = self.fusion_head(fused)

        return {
            "logit": logit,
            "aux_logits": aux_logits,
            "embeddings": embeddings,
        }

    def get_param_groups(self, lr_head: float, lr_backbone: float) -> List[Dict]:
        backbone_params = []
        head_params = []

        for name, enc in self.image_encoders.items():
            backbone_params.extend(enc.backbone.parameters())
            head_params.extend(enc.aux_head.parameters())

        if self.signal_encoder is not None:
            backbone_params.extend(self.signal_encoder.backbone.parameters())
            head_params.extend(self.signal_encoder.aux_head.parameters())
            if self.signal_encoder.use_lead_gate:
                head_params.extend(self.signal_encoder.lead_gate.parameters())

        if self.meta_mlp is not None:
            head_params.extend(self.meta_mlp.parameters())
        head_params.extend(self.fusion_head.parameters())

        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ]
