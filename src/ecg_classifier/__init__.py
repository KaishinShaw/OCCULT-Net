
import importlib
from typing import TYPE_CHECKING

_EXPORTS = {
    "TrainingConfig": "config",
    "MultimodalTrainingConfig": "config",
    "MultimodalFusionModel": "fusion_models",
    "MetaMLP": "fusion_models",
    "SignalEncoder": "signal_models",
    "ImageEncoder": "image_encoders",
    "ECGMultiModalDataset": "multimodal_dataset",
    "multimodal_collate_fn": "multimodal_dataset",
    "FusionTrainer": "fusion_trainer",
    "CombinedLoss": "losses",
    "youden_threshold": "metrics",
    "f1_best_threshold": "metrics",
    "point_metrics": "metrics",
    "bootstrap_ci": "metrics",
    "fit_temperature": "calibration",
    "apply_temperature": "calibration",
    "MultimodalExplainability": "multimodal_explainability",
    "preprocess_signal": "signal_preprocessing",
    "highpass_filter": "signal_preprocessing",
    "robust_normalize": "signal_preprocessing",
    "read_dat": "converter",
    "derive_12_leads": "converter",
    "convert_single_file": "converter",
    "batch_convert": "converter",
    "plot_ecg_clean": "converter",
    "plot_ecg_with_leads": "converter",
    "plot_ecg_full": "converter",
    "extract_file_id": "converter",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f".{module_name}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))


if TYPE_CHECKING:
    from .config import TrainingConfig, MultimodalTrainingConfig
    from .fusion_models import MultimodalFusionModel, MetaMLP
    from .signal_models import SignalEncoder
    from .image_encoders import ImageEncoder
    from .multimodal_dataset import ECGMultiModalDataset, multimodal_collate_fn
    from .fusion_trainer import FusionTrainer
    from .losses import CombinedLoss
    from .metrics import youden_threshold, f1_best_threshold, point_metrics, bootstrap_ci
    from .calibration import fit_temperature, apply_temperature
    from .multimodal_explainability import MultimodalExplainability
    from .signal_preprocessing import preprocess_signal, highpass_filter, robust_normalize
    from .converter import (read_dat, derive_12_leads, convert_single_file,
                            batch_convert, plot_ecg_clean, plot_ecg_with_leads,
                            plot_ecg_full, extract_file_id)
