
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ecg_classifier.config import MultimodalTrainingConfig
from ecg_classifier.fusion_models import MultimodalFusionModel
from ecg_classifier.multimodal_dataset import ECGMultiModalDataset, multimodal_collate_fn
from ecg_classifier.multimodal_explainability import MultimodalExplainability


def _resolve_split_path(data_path: str, split: str) -> str:
    p = Path(data_path)
    if p.parent.name in ("train", "valid", "test", "external_test"):
        return str(p.parent.parent / split / p.name)
    print(f"WARNING: cannot infer a split dir from {p}; using it as-is - this may be "
          f"TRAINING data. Explanations should use a held-out split.")
    return data_path


@torch.no_grad()
def _predict_probs(df, model, config, device):
    ds = ECGMultiModalDataset(
        df, image_views=config.image_views, use_signal=config.use_signal,
        meta_features=config.meta_features, image_size=config.image_size,
        aug_strategy="none", is_train=False, root_dir=".")
    dl = torch.utils.data.DataLoader(
        ds, batch_size=config.batch_size, shuffle=False,
        num_workers=config.n_workers, collate_fn=multimodal_collate_fn)
    model.eval().to(device)
    probs = []
    for batch in dl:
        for k, v in batch["views"].items():
            if v is not None:
                batch["views"][k] = v.to(device)
        if batch["signal"] is not None:
            batch["signal"] = batch["signal"].to(device)
        for k, v in batch["meta"].items():
            batch["meta"][k] = v.to(device)
        logit = model(batch)["logit"].squeeze(-1)
        probs.append(torch.sigmoid(logit).cpu().numpy())
    return np.concatenate(probs) if probs else np.array([])


def _select_cases(df, mode, n, model=None, config=None, device=None, seed=42):
    df = df.reset_index(drop=True)
    if mode == "first" or "label" not in df.columns:
        return df.head(n)
    if mode == "balanced":
        pos, neg = df[df["label"] == 1], df[df["label"] == 0]
        k = max(1, n // 2)
        take = pd.concat([pos.sample(min(k, len(pos)), random_state=seed),
                          neg.sample(min(n - k, len(neg)), random_state=seed)])
        return take.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df = df.assign(_prob=_predict_probs(df, model, config, device))
    if mode == "confident":
        df = df.assign(_margin=(df["_prob"] - 0.5).abs())
        out = df.sort_values("_margin", ascending=False).head(n)
        return out.drop(columns=["_prob", "_margin"]).reset_index(drop=True)
    if mode == "errors":
        df = df.assign(_pred=(df["_prob"] >= 0.5).astype(int))
        errs = df[df["_pred"] != df["label"]]
        out = (errs if len(errs) else df).head(n)
        return out.drop(columns=["_prob", "_pred"]).reset_index(drop=True)
    return df.head(n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--split", default="test",
                        choices=["train", "valid", "test", "external_test"])
    parser.add_argument("--select", default="first",
                        choices=["first", "balanced", "confident", "errors"])
    parser.add_argument("--image-dir", default=None)
    parser.add_argument("--fused-cam", action="store_true")
    args = parser.parse_args()

    config = MultimodalTrainingConfig.load(args.config)
    if args.data_path:
        config.data_path = args.data_path
    else:
        config.data_path = _resolve_split_path(config.data_path, args.split)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultimodalFusionModel(
        image_views=config.image_views,
        use_signal=config.use_signal,
        meta_features=config.meta_features,
        image_backbone=config.image_backbone,
        signal_backbone=config.signal_backbone,
        use_lead_gate=config.use_lead_gate,
        gate_mode=config.gate_mode,
        share_image_backbone=config.share_image_backbone,
        pretrained=False,
        fusion_hidden_dim=config.fusion_hidden_dim,
        dropout=config.dropout,
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    print(f"Loaded model from: {args.checkpoint}")

    df = pd.read_parquet(config.data_path)
    df = _select_cases(df, args.select, args.n_samples, model, config, device)
    print(f"Explaining {len(df)} case(s) from {config.data_path} "
          f"(split={args.split}, select={args.select})")
    dataset = ECGMultiModalDataset(
        df,
        image_views=config.image_views,
        use_signal=config.use_signal,
        meta_features=config.meta_features,
        image_size=config.image_size,
        aug_strategy="none",
        is_train=False,
        root_dir=".",
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=config.n_workers, collate_fn=multimodal_collate_fn,
    )

    output_dir = args.output_dir or str(config.experiment_dir / "explainability")
    explainer = MultimodalExplainability(model, config.image_backbone, device)
    explainer.generate_full_report(
        dataloader, output_dir, n_samples=args.n_samples,
        original_image_dir=args.image_dir, use_fused=args.fused_cam,
    )


if __name__ == "__main__":
    main()
