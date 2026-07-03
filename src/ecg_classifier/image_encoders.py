
from typing import Dict, List

import torch
import torch.nn as nn
from torchvision import models

try:
    import timm
    _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False


_BACKBONE_REGISTRY = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "resnet152": (models.resnet152, models.ResNet152_Weights.IMAGENET1K_V2),
    "regnet_y_8gf": (models.regnet_y_8gf, models.RegNet_Y_8GF_Weights.IMAGENET1K_V2),
    "regnet_y_32gf": (models.regnet_y_32gf, models.RegNet_Y_32GF_Weights.IMAGENET1K_V2),
    "efficientnet_b4": (models.efficientnet_b4, models.EfficientNet_B4_Weights.IMAGENET1K_V1),
    "densenet201": (models.densenet201, models.DenseNet201_Weights.IMAGENET1K_V1),
    "convnext_large": (models.convnext_large, models.ConvNeXt_Large_Weights.IMAGENET1K_V1),
}

_FEATURE_DIMS = {
    "resnet18": 512,
    "resnet50": 2048,
    "resnet152": 2048,
    "regnet_y_8gf": 2016,
    "regnet_y_32gf": 3712,
    "efficientnet_b4": 1792,
    "densenet201": 1920,
    "convnext_large": 1536,
}


class ImageEncoder(nn.Module):

    def __init__(self, backbone_name: str = "efficientnet_b4",
                 pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self._use_timm = False

        if backbone_name in _BACKBONE_REGISTRY:
            constructor, weights_enum = _BACKBONE_REGISTRY[backbone_name]
            weights = weights_enum if pretrained else None
            backbone = constructor(weights=weights)

            if hasattr(backbone, 'fc') and isinstance(backbone.fc, nn.Linear):
                feature_dim = backbone.fc.in_features
                backbone.fc = nn.Identity()
            elif hasattr(backbone, 'classifier'):
                if isinstance(backbone.classifier, nn.Sequential):
                    for layer in reversed(list(backbone.classifier)):
                        if isinstance(layer, nn.Linear):
                            feature_dim = layer.in_features
                            break
                    backbone.classifier = nn.Identity()
                elif isinstance(backbone.classifier, nn.Linear):
                    feature_dim = backbone.classifier.in_features
                    backbone.classifier = nn.Identity()
                else:
                    feature_dim = _FEATURE_DIMS.get(backbone_name, 512)
                    backbone.classifier = nn.Identity()
            else:
                feature_dim = _FEATURE_DIMS.get(backbone_name, 512)

            self.backbone = backbone

        elif _HAS_TIMM:
            self._use_timm = True
            try:
                self.backbone = timm.create_model(
                    backbone_name, pretrained=pretrained, num_classes=0
                )
            except Exception as e:
                raise ValueError(f"Unknown backbone: {backbone_name}. Error: {e}")
            with torch.no_grad():
                dummy = torch.randn(1, 3, 224, 224)
                feature_dim = self.backbone(dummy).shape[-1]
        else:
            supported = list(_BACKBONE_REGISTRY.keys())
            raise ValueError(
                f"Unknown backbone '{backbone_name}'. "
                f"Supported torchvision: {supported}. Install timm for more models."
            )

        self.feature_dim = feature_dim
        self.dropout = nn.Dropout(dropout)
        self.aux_head = nn.Linear(feature_dim, 1)
        self._frozen = False

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        self._frozen = True

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
        self._frozen = False

    def get_param_groups(self, lr_head: float, lr_backbone: float) -> List[Dict]:
        return [
            {"params": self.backbone.parameters(), "lr": lr_backbone},
            {"params": list(self.dropout.parameters()) + list(self.aux_head.parameters()),
             "lr": lr_head},
        ]

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        if features.dim() == 4:
            features = features.mean(dim=[-2, -1])
        elif features.dim() == 3:
            features = features.mean(dim=-1)
        aux_logit = self.aux_head(self.dropout(features))
        return {"embedding": features, "aux_logit": aux_logit}
