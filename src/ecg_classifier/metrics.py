from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

N_BOOT = 2000


def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[int(np.argmax(tpr - fpr))])


def f1_best_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    if len(thr) == 0:
        return 0.5
    f1s = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[int(np.argmax(f1s[:-1]))])


def point_metrics(y, p, thr) -> dict:
    pred = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    f1 = 2 * ppv * sens / max(ppv + sens, 1e-9)
    return dict(sens=sens, spec=spec, ppv=ppv, npv=npv, acc=acc, f1=f1,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def bootstrap_ci(y, p, fn, n_boot=N_BOOT, seed=42, groups=None):
    y = np.asarray(y)
    p = np.asarray(p)
    rng = np.random.default_rng(seed)
    n = len(y)
    out = []
    if groups is not None:
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
        for _ in range(n_boot):
            chosen = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by_group[g] for g in chosen])
            try:
                out.append(fn(y[idx], p[idx]))
            except Exception:
                pass
    else:
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            try:
                out.append(fn(y[idx], p[idx]))
            except Exception:
                pass
    if not out:
        return (np.nan, np.nan)
    out = np.array(out)
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))
