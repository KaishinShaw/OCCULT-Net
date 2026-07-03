from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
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
RUN_DIR     = ROOT / os.environ.get("ECG_RUN_DIR", "<RUN_DIR>")
PRED_DIR    = RUN_DIR / "predictions"
METRICS_CSV = RUN_DIR / "cycle_metrics.csv"
FEED_DIR    = ROOT / os.environ.get("ECG_FEED_DIR", "<FEED_DIR>")
OUT_DIR     = ROOT / os.environ.get("ECG_EVAL_OUT_DIR", "<EVAL_OUT_DIR>")
SPLITS = ("train", "valid", "test", "external_test")
SPLIT_LABEL = {
    "train":         "Training set",
    "valid":         "Validation set",
    "test":          "Internal test set",
    "external_test": "External test set",
}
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


def _load_model_for_cycle(cycle):
    if cycle in _MODEL_CACHE:
        return _MODEL_CACHE[cycle]
    cfg_p = RUN_DIR / "config.json"
    ckpt_p = RUN_DIR / "models" / f"cycle_{cycle:02d}.pt"
    if not cfg_p.exists() or not ckpt_p.exists():
        sys.exit(f"missing final-evaluation input: {cfg_p} or {ckpt_p}")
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
    _MODEL_CACHE[cycle] = (config, model, device)
    return _MODEL_CACHE[cycle]


@torch.no_grad()
def _predict_split(cycle, split, meta):
    config, model, device = _load_model_for_cycle(cycle)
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
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out_p = PRED_DIR / f"cycle_{cycle:02d}_{split}.pickle"
    pred.to_pickle(out_p)
    print(f"Generated final prediction cache: {out_p}")
    return pred


def evaluate(y, p, thr_youden, thr_f1, temperature: float = 1.0, groups=None):
    auroc = roc_auc_score(y, p)
    aupr  = average_precision_score(y, p)
    brier = brier_score_loss(y, p)
    auroc_ci = bootstrap_ci(y, p, roc_auc_score, groups=groups)
    aupr_ci  = bootstrap_ci(y, p, average_precision_score, groups=groups)
    brier_ci = bootstrap_ci(y, p, brier_score_loss, groups=groups)

    p_cal = apply_temperature(p, temperature)
    brier_cal = brier_score_loss(y, p_cal)
    brier_cal_ci = bootstrap_ci(y, p_cal, brier_score_loss, groups=groups)

    ym = point_metrics(y, p, thr_youden)
    fm = point_metrics(y, p, thr_f1)

    n_patients = int(len(np.unique(np.asarray(groups)))) if groups is not None else len(y)
    return {
        "n": len(y), "n_patients": n_patients,
        "pos": int(y.sum()), "neg": int(len(y) - y.sum()),
        "auroc": auroc, "auroc_ci_lo": auroc_ci[0], "auroc_ci_hi": auroc_ci[1],
        "aupr": aupr,   "aupr_ci_lo":  aupr_ci[0],  "aupr_ci_hi":  aupr_ci[1],
        "brier": brier, "brier_ci_lo": brier_ci[0], "brier_ci_hi": brier_ci[1],
        "temperature": temperature,
        "brier_cal": brier_cal, "brier_cal_ci_lo": brier_cal_ci[0],
        "brier_cal_ci_hi": brier_cal_ci[1],
        "youden_thr": thr_youden,
        "youden_sens": ym["sens"], "youden_spec": ym["spec"],
        "youden_ppv": ym["ppv"],   "youden_npv": ym["npv"],
        "youden_acc": ym["acc"],   "youden_f1":  ym["f1"],
        "youden_tn": ym["tn"], "youden_fp": ym["fp"],
        "youden_fn": ym["fn"], "youden_tp": ym["tp"],
        "f1_thr": thr_f1,
        "f1_sens": fm["sens"], "f1_spec": fm["spec"],
        "f1_ppv": fm["ppv"],   "f1_npv": fm["npv"],
        "f1_acc": fm["acc"],   "f1_f1":  fm["f1"],
        "f1_tn": fm["tn"], "f1_fp": fm["fp"],
        "f1_fn": fm["fn"], "f1_tp": fm["tp"],
    }


def select_best_cycle():
    if not METRICS_CSV.exists():
        sys.exit(f"missing {METRICS_CSV}; run scripts/train.py first")
    m = pd.read_csv(METRICS_CSV)
    return int(m.loc[m["valid_auroc"].idxmax(), "cycle"])


def load_split(cycle, split):
    pred_p = PRED_DIR / f"cycle_{cycle:02d}_{split}.pickle"
    meta_p = FEED_DIR / split / "metadata.parquet"
    if not meta_p.exists():
        sys.exit(f"missing metadata: {meta_p}")
    meta = pd.read_parquet(meta_p)
    pred = pd.read_pickle(pred_p) if pred_p.exists() else _predict_split(cycle, split, meta)
    cols = ["ecg_id", "omi_label"]
    if "patient_key" in meta.columns:
        cols.append("patient_key")
    df = pred.merge(meta[cols], on="ecg_id", how="left")
    assert df["omi_label"].notna().all(), f"OMI labels missing for {split}"
    return df


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_cycle = select_best_cycle()
    print(f"Selected cycle (by validation AUROC): {best_cycle}")
    print(f"Output dir: {OUT_DIR}\n")

    data = {}
    for split in SPLITS:
        df = load_split(best_cycle, split)
        data[split] = {
            "y_cb":  df["label"].astype(int).values,
            "y_omi": df["omi_label"].astype(int).values,
            "p":     df["prob"].astype(float).values,
            "n":     len(df),
            "groups": df["patient_key"].values if "patient_key" in df.columns else None,
        }

    v = data["valid"]
    thr_cb_y  = youden_threshold(v["y_cb"],  v["p"])
    thr_cb_f  = f1_best_threshold(v["y_cb"],  v["p"])
    thr_omi_y = youden_threshold(v["y_omi"], v["p"])
    thr_omi_f = f1_best_threshold(v["y_omi"], v["p"])
    print(f"Validation-fit thresholds  ACOMI: Youden={thr_cb_y:.3f} F1={thr_cb_f:.3f} | "
          f"OMI: Youden={thr_omi_y:.3f} F1={thr_omi_f:.3f}")

    T_cb  = fit_temperature(v["p"], v["y_cb"])
    T_omi = fit_temperature(v["p"], v["y_omi"])
    print(f"Validation-fit temperature ACOMI: T={T_cb:.3f} | OMI: T={T_omi:.3f} "
          f"(rescales probabilities for Brier/calibration; AUROC/sens/spec unchanged)")

    rows_acomi, rows_omi = [], []
    for split in SPLITS:
        d = data[split]
        m_cb  = evaluate(d["y_cb"],  d["p"], thr_cb_y,  thr_cb_f,
                         temperature=T_cb, groups=d["groups"])
        m_omi = evaluate(d["y_omi"], d["p"], thr_omi_y, thr_omi_f,
                         temperature=T_omi, groups=d["groups"])
        m_cb["split"]  = SPLIT_LABEL[split]
        m_omi["split"] = SPLIT_LABEL[split]
        rows_acomi.append(m_cb)
        rows_omi.append(m_omi)

        print(f"{split:14s} n={d['n']:5d} patients={m_cb['n_patients']:5d} "
              f"ACOMI(CB): AUROC={m_cb['auroc']:.4f} ({m_cb['auroc_ci_lo']:.3f}-{m_cb['auroc_ci_hi']:.3f}) "
              f"Sens={m_cb['youden_sens']:.3f} Spec={m_cb['youden_spec']:.3f}")
        print(f"{'':14s}        "
              f"OMI:       AUROC={m_omi['auroc']:.4f} ({m_omi['auroc_ci_lo']:.3f}-{m_omi['auroc_ci_hi']:.3f}) "
              f"Sens={m_omi['youden_sens']:.3f} Spec={m_omi['youden_spec']:.3f}")

    pd.DataFrame(rows_acomi).to_csv(OUT_DIR / "metrics_acomi.csv", index=False)
    pd.DataFrame(rows_omi).to_csv(OUT_DIR / "metrics_omi.csv", index=False)
    print(f"\nWrote {OUT_DIR / 'metrics_acomi.csv'}")
    print(f"      {OUT_DIR / 'metrics_omi.csv'}")


if __name__ == "__main__":
    main()
