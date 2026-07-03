
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import contextlib as _contextlib_for_patch
import torch as _torch_for_patch
def _noop_autocast(*args, **kwargs):
    return _contextlib_for_patch.nullcontext()
_torch_for_patch.cuda.amp.autocast = _noop_autocast

from ecg_classifier.config import MultimodalTrainingConfig
from ecg_classifier.fusion_trainer import FusionTrainer
from ecg_classifier.losses import CombinedLoss
from ecg_classifier.multimodal_dataset import ECGMultiModalDataset, multimodal_collate_fn

TRAINING_EVAL_SPLITS = ("train", "valid")
FINAL_SPLITS = ("train", "valid", "test", "external_test")


def build_dataset(df, config):
    return ECGMultiModalDataset(
        df,
        image_views=config.image_views,
        use_signal=config.use_signal,
        meta_features=config.meta_features,
        image_size=config.image_size,
        aug_strategy="none",
        is_train=False,
        age_mean=config.age_mean, age_std=config.age_std,
        root_dir=".",
    )


def build_eval_loader(df, config):
    ds = build_dataset(df, config)
    return DataLoader(ds, batch_size=config.batch_size, shuffle=False,
                      num_workers=config.n_workers, pin_memory=True,
                      collate_fn=multimodal_collate_fn)


def _recursive_to(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _recursive_to(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_recursive_to(v, device) for v in obj)
    return obj


def train_one_epoch(model, loader, optimizer, criterion, scheduler, scaler, device,
                    advance_scheduler: bool = True):
    model.train()
    total = 0.0
    n_batches = 0
    for batch in loader:
        batch = _recursive_to(batch, device)
        out = model(batch)
        losses = criterion(out, batch["label"])
        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        optimizer.step()
        if advance_scheduler:
            scheduler.step()
        total += losses["total"].item()
        n_batches += 1
    return total / max(n_batches, 1)


def render_curves(metrics: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not metrics:
        return
    df = pd.DataFrame(metrics)
    cyc = df["cycle"].values

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                          "axes.linewidth": 0.7,
                          "axes.spines.top": False, "axes.spines.right": False})
    colors = {"train": "#1f77b4", "valid": "#2ca02c"}

    for metric, ylabel, title in [
        ("loss",  "BCE loss",           "Loss over cycles"),
        ("auroc", "AUROC",              "AUROC over cycles"),
        ("aupr",  "AUPR",               "AUPR over cycles"),
    ]:
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        for s in TRAINING_EVAL_SPLITS:
            col = f"{s}_{metric}"
            if col not in df.columns:
                continue
            label = {"train": "training set", "valid": "validation set"}[s]
            ax.plot(cyc, df[col], "-o", color=colors[s], lw=1.5, ms=3, label=label)
        ax.set_xlabel("cycle")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25, linewidth=0.4)
        ax.legend(frameon=False, loc="best")
        fig.tight_layout()
        for ext in ("pdf", "svg", "png"):
            fig.savefig(out_dir / f"{metric}_curve.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--cycles", type=int, default=None)
    args = parser.parse_args()

    raw_cfg = json.loads(Path(args.config).read_text())
    cycles_from_cfg = raw_cfg.pop("cycles", 30)
    feed_dir_from_cfg = raw_cfg.pop("feed_dir", "<FEED_DIR>")
    config = MultimodalTrainingConfig(**raw_cfg)
    cycles = args.cycles if args.cycles is not None else cycles_from_cfg
    feed_dir = Path(feed_dir_from_cfg)
    feed_dir_p = feed_dir if feed_dir.is_absolute() else Path.cwd() / feed_dir
    paths = {s: feed_dir_p / s / "metadata.parquet" for s in FINAL_SPLITS}
    for name, p in paths.items():
        if not p.exists():
            sys.exit(f"missing {name} data at {p}")

    dfs = {s: pd.read_parquet(paths[s]) for s in TRAINING_EVAL_SPLITS}
    for s in TRAINING_EVAL_SPLITS:
        print(f"{s:14s}: {len(dfs[s])} samples  "
              f"label dist={dfs[s]['label'].value_counts().to_dict()}")

    config.data_path = str(paths["train"])
    trainer = FusionTrainer(config)
    result_dir = Path(config.output_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    models_dir = result_dir / "models"
    preds_dir  = result_dir / "predictions"
    figures_dir = result_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    with open(result_dir / "config.json", "w") as f:
        json.dump(config.to_dict(), f, indent=2)

    if not torch.cuda.is_available():
        sys.exit("CUDA not available - training requires a working NVIDIA GPU. "
                 "Fix the driver and rerun.")
    device = torch.device("cuda")

    train_loader, _ = trainer.create_dataloaders(dfs["train"], dfs["train"])
    eval_loaders = {s: build_eval_loader(dfs[s], config) for s in TRAINING_EVAL_SPLITS}

    model = trainer.create_model().to(device)
    if config.pretrained_model is not None:
        trainer.load_pretrained(model, config.pretrained_model)
    model = model.float()
    dtype_summary = {}
    for p in model.parameters():
        dtype_summary[str(p.dtype)] = dtype_summary.get(str(p.dtype), 0) + 1
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Model dtype distribution: {dtype_summary}")
    print(f"Pretrained:   {config.pretrained_model}")

    param_groups = model.get_param_groups(
        lr_head=config.init_lr,
        lr_backbone=config.init_lr * config.finetune_lr_factor,
    )
    optimizer = torch.optim.AdamW(param_groups, weight_decay=5e-4)

    steps_per_cycle = len(train_loader)
    total_steps = cycles * steps_per_cycle
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=config.min_lr)

    criterion = CombinedLoss(
        pos_weight=config.pos_weight,
        aux_loss_weight=config.aux_loss_weight,
        ranking_loss_weight=config.ranking_loss_weight,
        label_smoothing=config.label_smoothing,
    ).to(device)
    scaler = None


    metrics = []

    for cycle in range(cycles):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion,
                                      scheduler, scaler, device, advance_scheduler=True)

        cycle_row = {"cycle": cycle,
                     "lr": optimizer.param_groups[0]["lr"],
                     "train_epoch_loss": train_loss}
        for s in TRAINING_EVAL_SPLITS:
            auroc, aupr, loss, pred_df = trainer.evaluate(
                eval_loaders[s], model, criterion, device)
            cycle_row[f"{s}_loss"]  = loss
            cycle_row[f"{s}_auroc"] = auroc
            cycle_row[f"{s}_aupr"]  = aupr
            pred_df.to_pickle(str(preds_dir / f"cycle_{cycle:02d}_{s}.pickle"))

        torch.save(model.state_dict(), str(models_dir / f"cycle_{cycle:02d}.pt"))

        cycle_row["time_s"] = time.time() - t0
        metrics.append(cycle_row)

        pd.DataFrame(metrics).to_csv(result_dir / "cycle_metrics.csv", index=False)
        render_curves(metrics, figures_dir)

        print(
            f"Cycle {cycle:2d}/{cycles} | "
            f"train_loss={train_loss:.4f} | "
            f"train_AUC={cycle_row['train_auroc']:.4f} "
            f"valid_AUC={cycle_row['valid_auroc']:.4f} | "
            f"{cycle_row['time_s']:.1f}s",
            flush=True
        )

    manifest = {
        "scheme": "continue-training on the training split only",
        "cycles": cycles,
        "epochs_equivalent": cycles,
        "train_loader": "train split only",
        "eval_at_end_of_cycle": "train / valid only",
        "final_evaluation": "test / external_test predictions are generated after the validation-selected cycle is fixed",
        "n_train": len(dfs["train"]),
        "n_valid": len(dfs["valid"]),
        "split_metadata": {s: str(paths[s]) for s in FINAL_SPLITS},
        "pretrained_model": str(config.pretrained_model) if config.pretrained_model else None,
    }
    with open(result_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Training complete - {cycles} cycles.")
    print(f"  cycle_metrics.csv : {len(metrics)} cycles")
    print(f"  models/cycle_NN.pt: {len(metrics)} checkpoints")
    print(f"  predictions/      : {len(metrics) * len(TRAINING_EVAL_SPLITS)} pickles")
    print(f"  figures/{{loss,auroc,aupr}}_curve.{{pdf,svg,png}}: live curves")
    print(f"\nNext: python3 scripts/generate_report.py --data-dir {result_dir}")
    print(f"{'='*70}", flush=True)


if __name__ == "__main__":
    main()
