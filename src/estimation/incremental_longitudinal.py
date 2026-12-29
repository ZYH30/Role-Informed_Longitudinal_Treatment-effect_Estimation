"""Small, auditable utilities for longitudinal incremental interventions."""

from __future__ import annotations

import numpy as np
import pandas as pd


NORMAL_975 = 1.959963984540054


def incremental_probability(propensity: np.ndarray, delta: float) -> np.ndarray:
    """Return q_delta(A=1|H) after multiplying treatment odds by delta."""
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be finite and strictly positive")
    g = np.asarray(propensity, dtype=float)
    if np.any(~np.isfinite(g)) or np.any((g < 0) | (g > 1)):
        raise ValueError("propensity must be finite and in [0, 1]")
    denominator = 1.0 - g + delta * g
    return delta * g / denominator


def incremental_density_ratio(
    action: np.ndarray, propensity: np.ndarray, delta: float
) -> np.ndarray:
    """Return q_delta(A|H)/g(A|H) using its positivity-robust algebraic form."""
    a = np.asarray(action, dtype=int)
    if np.any((a != 0) & (a != 1)):
        raise ValueError("action must be binary")
    g = np.asarray(propensity, dtype=float)
    q = incremental_probability(g, delta)
    del q  # validation and denominator are shared with the probability function
    denominator = 1.0 - g + delta * g
    return np.where(a == 1, delta / denominator, 1.0 / denominator)


def effective_sample_size(weight: np.ndarray) -> float:
    values = np.asarray(weight, dtype=float)
    if values.size == 0 or np.any(~np.isfinite(values)):
        return np.nan
    squared = float(np.square(values).sum())
    return float(values.sum() ** 2 / squared) if squared > 0 else np.nan


def cluster_influence_se(influence: np.ndarray, clusters: np.ndarray) -> float:
    """Cluster-robust SE for a mean estimator from stay-level influence values."""
    influence = np.asarray(influence, dtype=float)
    clusters = np.asarray(clusters)
    if influence.shape[0] != clusters.shape[0]:
        raise ValueError("influence and clusters must have equal length")
    if influence.size == 0 or np.any(~np.isfinite(influence)):
        return np.nan
    centered = influence - influence.mean()
    sums = pd.Series(centered).groupby(pd.Series(clusters), sort=False).sum().to_numpy()
    n_clusters = len(sums)
    if n_clusters < 2:
        return np.nan
    variance = (n_clusters / (n_clusters - 1.0)) * np.square(sums).sum()
    variance /= influence.size**2
    return float(np.sqrt(max(variance, 0.0)))


def mean_estimate(values: np.ndarray, clusters: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    estimate = float(values.mean())
    se = cluster_influence_se(values - estimate, clusters)
    return {
        "estimate": estimate,
        "se": se,
        "ci_lower": estimate - NORMAL_975 * se,
        "ci_upper": estimate + NORMAL_975 * se,
    }


def hajek_estimate(
    outcome: np.ndarray, weight: np.ndarray, clusters: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    outcome = np.asarray(outcome, dtype=float)
    weight = np.asarray(weight, dtype=float)
    mean_weight = float(weight.mean())
    if not np.isfinite(mean_weight) or mean_weight <= 0:
        raise ValueError("mean weight must be finite and positive")
    estimate = float(np.sum(weight * outcome) / np.sum(weight))
    influence = weight * (outcome - estimate) / mean_weight
    se = cluster_influence_se(influence, clusters)
    result = {
        "estimate": estimate,
        "se": se,
        "ci_lower": estimate - NORMAL_975 * se,
        "ci_upper": estimate + NORMAL_975 * se,
    }
    return result, influence


def summarize_weight(weight: np.ndarray) -> dict[str, float]:
    values = np.asarray(weight, dtype=float)
    order = np.sort(values)[::-1]
    top_n = max(1, int(np.ceil(0.01 * len(order))))
    ess = effective_sample_size(values)
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "sd": float(values.std()),
        "minimum": float(values.min()),
        "p01": float(np.quantile(values, 0.01)),
        "p50": float(np.quantile(values, 0.50)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "maximum": float(values.max()),
        "ess": ess,
        "ess_fraction": ess / len(values),
        "top_1pct_weight_share": float(order[:top_n].sum() / order.sum()),
    }
