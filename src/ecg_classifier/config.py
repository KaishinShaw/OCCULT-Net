
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, List


@dataclass
class TrainingConfig:

    data_path: str = "./data/metadata.parquet"
    image_dir: str = "./data/images"
    output_dir: str = "./outputs"
    outcome: str = "CompletelyBlocked_Classification"

    model: str = "regnet_y_32gf"
    model_source: str = "torchvision"
    weights: str = "RegNet_Y_32GF_Weights"

    epochs: int = 15
    batch_size: int = 16
    n_workers: int = 4
    image_size: int = 448

    init_lr: float = 1e-4
    max_lr: float = 5e-4
    min_lr: float = 1e-7
    scheduler: str = "cosine"

    ce_loss: bool = True

    random_state: int = 42

    perform_ext_val: bool = False
    ext_val_site: str = "<EXT_VAL_SITE>"

    extra_epochs: int = 5

    def __post_init__(self):
        if self.model_source == 'torchvision' and self.weights == 'auto':
            model_name = self.model.split('_')[0].title()
            if self.model.startswith('resnet'):
                depth = ''.join(filter(str.isdigit, self.model))
                self.weights = f"ResNet{depth}_Weights"
            elif self.model.startswith('regnet'):
                parts = self.model.split('_')
                self.weights = f"RegNet_{parts[1].upper()}_{parts[2].upper()}_Weights"
            elif self.model.startswith('densenet'):
                depth = ''.join(filter(str.isdigit, self.model))
                self.weights = f"DenseNet{depth}_Weights"
            elif self.model.startswith('efficientnet'):
                variant = self.model.split('_')[1].upper()
                self.weights = f"EfficientNet_{variant}_Weights"
            elif self.model.startswith('convnext'):
                size = self.model.split('_')[1].title()
                self.weights = f"ConvNeXt_{size}_Weights"

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'TrainingConfig':
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(**data)

    @property
    def experiment_dir(self) -> Path:
        return Path(self.output_dir) / self.outcome / self.model

    @property
    def checkpoint_dir(self) -> Path:
        return self.experiment_dir / "checkpoints"

    @property
    def figures_dir(self) -> Path:
        return self.experiment_dir / "figures"

    @property
    def explainability_dir(self) -> Path:
        return self.experiment_dir / "explainability"

    @property
    def attention_analysis_dir(self) -> Path:
        return self.experiment_dir / "attention_analysis"

    @property
    def predictions_dir(self) -> Path:
        return self.experiment_dir / "predictions"

    @property
    def models_dir(self) -> Path:
        return self.checkpoint_dir / "models"


@dataclass
class MultimodalTrainingConfig(TrainingConfig):

    data_path: str = "./data/metadata_v2.parquet"
    signal_dir: str = "./data/signal"
    image_dirs: Dict[str, str] = field(default_factory=lambda: {
        "clean": "./data/images_clean",
        "with_leads": "./data/images_with_leads",
        "full": "./data/images_full",
    })

    image_views: List[str] = field(default_factory=lambda: ["clean", "with_leads", "full"])
    use_signal: bool = True
    meta_features: List[str] = field(default_factory=lambda: ["age", "gender"])

    age_mean: float = 64.0
    age_std: float = 12.2

    image_backbone: str = "efficientnet_b4"
    signal_backbone: str = "resnet1d18"
    use_lead_gate: bool = True
    gate_mode: str = "softmax12"
    share_image_backbone: bool = True
    fusion_hidden_dim: int = 256
    dropout: float = 0.3

    aux_loss_weight: float = 0.3
    ranking_loss_weight: float = 0.0
    label_smoothing: float = 0.05

    aug_strategy: str = "medium"

    use_weighted_sampler: bool = True
    pos_weight: float = 1.2

    pretrained_model: Optional[str] = None
    finetune_lr_factor: float = 0.01

    image_size: int = 224
    batch_size: int = 8
    ce_loss: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, Path):
                d[k] = str(v)
            else:
                d[k] = v
        return d

    @classmethod
    def load(cls, path: str) -> 'MultimodalTrainingConfig':
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(**data)

    @property
    def experiment_dir(self) -> Path:
        tag = f"v2_{self.image_backbone}"
        if self.use_signal:
            tag += "_signal"
        if self.meta_features:
            tag += "_meta"
        return Path(self.output_dir) / self.outcome / tag
