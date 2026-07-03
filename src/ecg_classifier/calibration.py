
from __future__ import annotations

import numpy as np

try:
    from scipy.optimize import minimize_scalar
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

_EPS = 1e-6


def _prob_to_logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _nll(T: float, z: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(_sigmoid(z / T), _EPS, 1.0 - _EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fit_temperature(p_val, y_val, bounds=(0.05, 20.0)) -> float:
    y = np.asarray(y_val, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return 1.0
    z = _prob_to_logit(p_val)
    if not _HAS_SCIPY:
        grid = np.linspace(bounds[0], bounds[1], 200)
        T = float(grid[int(np.argmin([_nll(t, z, y) for t in grid]))])
        return T if np.isfinite(T) and T > 0 else 1.0
    res = minimize_scalar(_nll, args=(z, y), bounds=bounds, method="bounded")
    T = float(res.x) if getattr(res, "success", True) else 1.0
    return T if np.isfinite(T) and T > 0 else 1.0


def apply_temperature(p, T: float) -> np.ndarray:
    if T is None or not np.isfinite(T) or T <= 0:
        return np.asarray(p, dtype=np.float64)
    return _sigmoid(_prob_to_logit(p) / float(T))
