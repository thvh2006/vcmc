"""Discrimination, calibration and stability metrics, with stratified bootstrap CIs."""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


def auc(y, p) -> float:
    return float(roc_auc_score(y, p))


def gini(y, p) -> float:
    return 2 * auc(y, p) - 1


def ks(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def brier(y, p) -> float:
    return float(brier_score_loss(y, p))


def logloss(y, p) -> float:
    return float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12)))


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error with equal-frequency bins (stable under class imbalance)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p)
    total = 0.0
    for idx in np.array_split(order, bins):
        if len(idx):
            total += len(idx) * abs(y[idx].mean() - p[idx].mean())
    return float(total / len(y))


METRICS: dict[str, Callable] = {"auc": auc, "gini": gini, "ks": ks, "brier": brier, "logloss": logloss, "ece": ece}


def bootstrap_ci(y, p, fn: Callable, n: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple:
    """Stratified bootstrap (resample bads and goods separately so every replicate has both)."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = np.empty(n)
    for i in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals[i] = fn(y[idx], p[idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def summarize(y, p, n_boot: int = 1000, seed: int = 0, ece_bins: int = 10, ci_for: tuple | None = None) -> dict:
    out = {"n": int(len(y)), "n_bad": int(np.sum(y)), "bad_rate": float(np.mean(y)),
           "mean_pd": float(np.mean(p))}
    for name, fn in METRICS.items():
        f = (lambda a, b: ece(a, b, ece_bins)) if name == "ece" else fn
        out[name] = f(y, p)
        if ci_for is None or name in ci_for:
            out[f"{name}_ci"] = bootstrap_ci(y, p, f, n_boot, seed)
    return out


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index, bins from `expected` quantiles."""
    e = np.asarray(expected, float)
    a = np.asarray(actual, float)
    e, a = e[np.isfinite(e)], a[np.isfinite(a)]
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-6, None), np.clip(pa, 1e-6, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))
