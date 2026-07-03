from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.calibration import calibration_curve
from sklearn.metrics import (auc, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecg_classifier.calibration import fit_temperature, apply_temperature
from ecg_classifier.config import MultimodalTrainingConfig
from ecg_classifier.fusion_models import MultimodalFusionModel
from ecg_classifier.metrics import (youden_threshold, f1_best_threshold,
                                    point_metrics, bootstrap_ci)
from ecg_classifier.multimodal_dataset import (
    ECGMultiModalDataset, multimodal_collate_fn,
)

ROOT = Path(os.environ.get("ECG_ROOT", Path(__file__).resolve().parents[1]))
DEFAULT_DIR = ROOT / os.environ.get("ECG_RUN_DIR", "<RUN_DIR>")
DEFAULT_FEED_DIR = ROOT / os.environ.get("ECG_FEED_DIR", "<FEED_DIR>")

SPLITS = ("train", "valid", "test", "external_test")
CYCLE_SPLITS = ("train", "valid")
SPLIT_LABEL = {"train": "Training set", "valid": "Validation set",
               "test":  "Internal test set", "external_test": "External test set"}
SPLIT_COLOR = {"train": "#1f77b4", "valid": "#2ca02c",
               "test":  "#d62728", "external_test": "#9467bd"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
_MODEL_CACHE = {}


def _move_batch_to_device(batch, device):
    batch["label"] = batch["label"].to(device)
    for k, v in batch["views"].items():
        if v is not None:
            batch["views"][k] = v.to(device)
    if batch["signal"] is not None:
        batch["signal"] = batch["signal"].to(device)
    for k, v in batch["meta"].items():
        batch["meta"][k] = v.to(device)
    return batch


def _load_model_for_cycle(data_dir: Path, cycle: int):
    key = (str(data_dir), cycle)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    cfg_p = data_dir / "config.json"
    ckpt_p = data_dir / "models" / f"cycle_{cycle:02d}.pt"
    if not cfg_p.exists() or not ckpt_p.exists():
        sys.exit(f"missing final-report input: {cfg_p} or {ckpt_p}")
    config = MultimodalTrainingConfig.load(str(cfg_p))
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
    state = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model = model.float().to(device).eval()
    _MODEL_CACHE[key] = (config, model, device)
    return _MODEL_CACHE[key]


@torch.no_grad()
def _predict_split(data_dir: Path, feed_dir: Path, cycle: int, split: str) -> pd.DataFrame:
    meta_p = feed_dir / split / "metadata.parquet"
    if not meta_p.exists():
        sys.exit(f"missing metadata: {meta_p}")
    meta = pd.read_parquet(meta_p)
    config, model, device = _load_model_for_cycle(data_dir, cycle)
    ds = ECGMultiModalDataset(
        meta,
        image_views=config.image_views,
        use_signal=config.use_signal,
        meta_features=config.meta_features,
        image_size=config.image_size,
        aug_strategy="none",
        is_train=False,
        age_mean=config.age_mean,
        age_std=config.age_std,
        root_dir=".",
    )
    dl = DataLoader(
        ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.n_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=multimodal_collate_fn,
    )
    ids, labels, probs = [], [], []
    for batch in dl:
        batch = _move_batch_to_device(batch, device)
        out = model(batch)
        ids.extend(batch["sample_id"])
        labels.extend(batch["label"].detach().cpu().numpy())
        probs.extend(torch.sigmoid(out["logit"].squeeze(-1)).detach().cpu().numpy())
    pred = pd.DataFrame({"ecg_id": ids, "label": labels, "prob": probs})
    pred_dir = data_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_p = pred_dir / f"cycle_{cycle:02d}_{split}.pickle"
    pred.to_pickle(out_p)
    print(f"Generated final prediction cache: {out_p}")
    return pred


def _load_prediction(data_dir: Path, feed_dir: Path, cycle: int, split: str) -> pd.DataFrame:
    p = data_dir / "predictions" / f"cycle_{cycle:02d}_{split}.pickle"
    if p.exists():
        return pd.read_pickle(p)
    return _predict_split(data_dir, feed_dir, cycle, split)

def per_split_metrics(y, p, thr_youden, thr_f1, temperature: float = 1.0, groups=None):
    auroc = roc_auc_score(y, p)
    aupr  = average_precision_score(y, p)
    brier = brier_score_loss(y, p)
    pm_y = point_metrics(y, p, thr_youden)
    sens, spec = pm_y["sens"], pm_y["spec"]
    f1 = point_metrics(y, p, thr_f1)["f1"]
    auroc_ci = bootstrap_ci(y, p, roc_auc_score, groups=groups)
    aupr_ci  = bootstrap_ci(y, p, average_precision_score, groups=groups)
    brier_ci = bootstrap_ci(y, p, brier_score_loss, groups=groups)
    brier_cal = brier_score_loss(y, apply_temperature(p, temperature))
    return {
        "auroc": auroc, "auroc_ci_lo": auroc_ci[0], "auroc_ci_hi": auroc_ci[1],
        "aupr":  aupr,  "aupr_ci_lo":  aupr_ci[0],  "aupr_ci_hi":  aupr_ci[1],
        "brier": brier, "brier_ci_lo": brier_ci[0], "brier_ci_hi": brier_ci[1],
        "temperature": temperature, "brier_cal": brier_cal,
        "youden_thr": thr_youden, "youden_sens": sens, "youden_spec": spec,
        "f1_thr": thr_f1, "f1": f1,
    }


def _save_all(fig, fig_dir: Path, name: str):
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(fig_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_loss_over_cycles(df: pd.DataFrame, fig_dir: Path):
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for s in CYCLE_SPLITS:
        col = f"{s}_loss"
        if col in df.columns:
            ax.plot(df["cycle"], df[col], "-o", lw=1.5, ms=3,
                    color=SPLIT_COLOR[s], label=SPLIT_LABEL[s])
    ax.set_xlabel("Cycle"); ax.set_ylabel("BCE loss")
    ax.set_title("Loss over training cycles")
    ax.grid(alpha=0.25, linewidth=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_all(fig, fig_dir, "01_loss_over_cycles")
    return fig


def fig_metric_over_cycles(df: pd.DataFrame, fig_dir: Path, metric: str, ylabel: str, idx: int):
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for s in CYCLE_SPLITS:
        col = f"{s}_{metric}"
        if col in df.columns:
            ax.plot(df["cycle"], df[col], "-o", lw=1.5, ms=3,
                    color=SPLIT_COLOR[s], label=SPLIT_LABEL[s])
    ax.set_xlabel("Cycle"); ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} over training cycles")
    ax.grid(alpha=0.25, linewidth=0.4)
    ax.legend(frameon=False)
    ax.set_ylim(top=1.0)
    fig.tight_layout()
    _save_all(fig, fig_dir, f"{idx:02d}_{metric}_over_cycles")
    return fig


def fig_roc_per_split(preds: dict, best_cycle: int, fig_dir: Path):
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    for s in SPLITS:
        df = preds[s]
        y, p = df["label"].astype(int).values, df["prob"].values
        fpr, tpr, _ = roc_curve(y, p)
        a = roc_auc_score(y, p)
        ax.plot(fpr, tpr, lw=1.4, color=SPLIT_COLOR[s],
                label=f"{SPLIT_LABEL[s]} (AUROC = {a:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=0.6)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    ax.set_aspect("equal")
    fig.tight_layout()
    _save_all(fig, fig_dir, "05_roc_per_split")
    return fig


def fig_pr_per_split(preds: dict, best_cycle: int, fig_dir: Path):
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    for s in SPLITS:
        df = preds[s]
        y, p = df["label"].astype(int).values, df["prob"].values
        prec, rec, _ = precision_recall_curve(y, p)
        a = average_precision_score(y, p)
        ax.plot(rec, prec, lw=1.4, color=SPLIT_COLOR[s],
                label=f"{SPLIT_LABEL[s]} (AUPR = {a:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)
    ax.set_aspect("equal")
    fig.tight_layout()
    _save_all(fig, fig_dir, "06_pr_per_split")
    return fig


def fig_confusion_matrices(preds: dict, fig_dir: Path, thr_youden: float, thr_f1: float):
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.5))
    for col, s in enumerate(SPLITS):
        df = preds[s]
        y, p = df["label"].astype(int).values, df["prob"].values
        yt, ft = thr_youden, thr_f1
        cm_y = confusion_matrix(y, (p >= yt).astype(int), labels=[0, 1])
        cm_f = confusion_matrix(y, (p >= ft).astype(int), labels=[0, 1])
        for row, (cm, label, thr) in enumerate([(cm_y, "Youden", yt), (cm_f, "F1-best", ft)]):
            ax = axes[row, col]
            ax.imshow(cm, cmap="Blues", aspect="equal")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred 0", "Pred 1"]); ax.set_yticklabels(["True 0", "True 1"])
            if row == 0:
                ax.set_title(f"{SPLIT_LABEL[s]}", fontsize=9)
            ax.set_xlabel(f"{label} thr={thr:.3f}", fontsize=7.5)
    fig.suptitle("Confusion matrices at Youden and F1-best thresholds", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_all(fig, fig_dir, "07_confusion_matrices")
    return fig


def fig_calibration(preds: dict, fig_dir: Path, temperature: float = 1.0,
                    name: str = "08_calibration"):
    calibrated = abs(temperature - 1.0) > 1e-6
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    for s in SPLITS:
        df = preds[s]
        y, p = df["label"].astype(int).values, df["prob"].values
        if calibrated:
            p = apply_temperature(p, temperature)
        prob_true, prob_pred = calibration_curve(y, p, n_bins=10, strategy="uniform")
        ax.plot(prob_pred, prob_true, "-o", lw=1.4, ms=4, color=SPLIT_COLOR[s],
                label=SPLIT_LABEL[s])
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=0.6, label="Perfectly calibrated")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
    title = "Reliability (calibration) diagram"
    if calibrated:
        title += f"\nafter temperature scaling (T={temperature:.3f}, fit on validation)"
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_aspect("equal")
    fig.tight_layout()
    _save_all(fig, fig_dir, name)
    return fig


def render_metrics_table_page(pdf: PdfPages, metrics_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis("off")
    ax.set_title("Per-cycle metrics - training and validation", fontsize=12, loc="left")

    cycle_splits = [s for s in CYCLE_SPLITS
                    if f"{s}_auroc" in metrics_df.columns and f"{s}_loss" in metrics_df.columns]
    cols = ["cycle", "lr"] + [f"{s}_auroc" for s in cycle_splits] + [f"{s}_loss" for s in cycle_splits]
    sub = metrics_df[cols].copy()
    sub.columns = ["Cycle", "LR"] + [f"AUROC ({SPLIT_LABEL[s].split(' ')[0]})" for s in cycle_splits] + \
                  [f"Loss ({SPLIT_LABEL[s].split(' ')[0]})" for s in cycle_splits]
    sub_round = sub.copy()
    sub_round["LR"] = sub_round["LR"].map(lambda x: f"{x:.2e}")
    for c in sub_round.columns[2:]:
        sub_round[c] = sub_round[c].map(lambda x: f"{x:.4f}")

    tbl = ax.table(cellText=sub_round.values, colLabels=sub_round.columns,
                   loc="center", cellLoc="center", colLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(7)
    tbl.scale(1.0, 1.3)
    pdf.savefig(fig); plt.close(fig)


def render_best_cycle_summary_table(pdf: PdfPages, preds: dict, best_cycle: int,
                                    thr_youden: float, thr_f1: float,
                                    temperature: float = 1.0):
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.axis("off")
    ax.set_title(f"Detailed metrics at best cycle (= {best_cycle}); Brier(cal) = "
                 f"temperature-scaled (T={temperature:.3f})", fontsize=11, loc="left")
    rows = []
    for s in SPLITS:
        df = preds[s]
        y, p = df["label"].astype(int).values, df["prob"].values
        groups = df["patient_key"].values if "patient_key" in df.columns else None
        m = per_split_metrics(y, p, thr_youden, thr_f1, temperature=temperature, groups=groups)
        rows.append({
            "Set": SPLIT_LABEL[s],
            "n": len(y),
            "AUROC (95% CI)": f"{m['auroc']:.3f} ({m['auroc_ci_lo']:.3f}, {m['auroc_ci_hi']:.3f})",
            "AUPR (95% CI)":  f"{m['aupr']:.3f} ({m['aupr_ci_lo']:.3f}, {m['aupr_ci_hi']:.3f})",
            "Brier (95% CI)": f"{m['brier']:.3f} ({m['brier_ci_lo']:.3f}, {m['brier_ci_hi']:.3f})",
            "Brier(cal)": f"{m['brier_cal']:.3f}",
            "Youden thr": f"{m['youden_thr']:.3f}",
            "Sens": f"{m['youden_sens']:.3f}",
            "Spec": f"{m['youden_spec']:.3f}",
            "F1 thr": f"{m['f1_thr']:.3f}",
            "F1": f"{m['f1']:.3f}",
        })
    df_tbl = pd.DataFrame(rows)
    tbl = ax.table(cellText=df_tbl.values, colLabels=df_tbl.columns,
                   loc="center", cellLoc="center", colLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(8)
    tbl.scale(1.0, 1.4)
    pdf.savefig(fig); plt.close(fig)


def render_figure_page(pdf: PdfPages, fig):
    pdf.savefig(fig); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(DEFAULT_DIR))
    parser.add_argument("--feed-dir", default=str(DEFAULT_FEED_DIR))
    parser.add_argument("--epoch", default="best")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    csv = data_dir / "cycle_metrics.csv"
    if not csv.exists():
        sys.exit(f"missing {csv}; training has not produced metrics yet.")
    metrics_df = pd.read_csv(csv)
    print(f"Loaded {len(metrics_df)} cycles from {csv}")

    manifest = json.loads((data_dir / "manifest.json").read_text()) \
        if (data_dir / "manifest.json").exists() else {}

    if args.epoch == "best":
        best_cycle = int(metrics_df.loc[metrics_df["valid_auroc"].idxmax(), "cycle"])
    else:
        best_cycle = int(args.epoch)
    print(f"Best/selected cycle: {best_cycle}")

    feed_dir = Path(args.feed_dir).resolve()

    preds = {}
    for s in SPLITS:
        preds[s] = _load_prediction(data_dir, feed_dir, best_cycle, s)

    for s in SPLITS:
        meta_p = feed_dir / s / "metadata.parquet"
        if meta_p.exists():
            meta = pd.read_parquet(meta_p)
            if "patient_key" in meta.columns:
                preds[s] = preds[s].merge(meta[["ecg_id", "patient_key"]],
                                          on="ecg_id", how="left")

    yv = preds["valid"]["label"].astype(int).values
    pv = preds["valid"]["prob"].values
    thr_youden = youden_threshold(yv, pv)
    thr_f1 = f1_best_threshold(yv, pv)
    temperature = fit_temperature(pv, yv)
    print(f"Validation-fit thresholds: Youden={thr_youden:.3f} F1={thr_f1:.3f} | "
          f"temperature T={temperature:.3f}")

    fig_dir = data_dir / "report_figures"
    tbl_dir = data_dir / "report_tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)


    metrics_df.to_csv(tbl_dir / "per_cycle_metrics.csv", index=False)
    best_rows = []
    for s in SPLITS:
        df = preds[s]
        y, p = df["label"].astype(int).values, df["prob"].values
        groups = df["patient_key"].values if "patient_key" in df.columns else None
        m = per_split_metrics(y, p, thr_youden, thr_f1, temperature=temperature, groups=groups)
        m["set"] = SPLIT_LABEL[s]; m["n"] = len(y); m["cycle"] = best_cycle
        m["n_patients"] = int(pd.Series(groups).nunique()) if groups is not None else len(y)
        best_rows.append(m)
    pd.DataFrame(best_rows).to_csv(tbl_dir / "best_cycle_metrics.csv", index=False)

    out_pdf = data_dir / "report.pdf"
    with PdfPages(out_pdf) as pdf:
        render_metrics_table_page(pdf, metrics_df)
        render_best_cycle_summary_table(pdf, preds, best_cycle, thr_youden, thr_f1,
                                        temperature=temperature)
        for fig_fn in [fig_loss_over_cycles(metrics_df, fig_dir),
                        fig_metric_over_cycles(metrics_df, fig_dir, "auroc", "AUROC", 2),
                        fig_metric_over_cycles(metrics_df, fig_dir, "aupr",  "AUPR",  3),
                        fig_roc_per_split(preds, best_cycle, fig_dir),
                        fig_pr_per_split(preds, best_cycle, fig_dir),
                        fig_confusion_matrices(preds, fig_dir, thr_youden, thr_f1),
                        fig_calibration(preds, fig_dir),
                        fig_calibration(preds, fig_dir, temperature=temperature,
                                        name="08b_calibration_temp_scaled")]:
            pdf.savefig(fig_fn); plt.close(fig_fn)

    print(f"\nReport written:\n  {out_pdf}\n  figures/: {fig_dir}\n  tables/: {tbl_dir}")


if __name__ == "__main__":
    main()
