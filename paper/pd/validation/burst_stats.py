"""Event matching and seed-level statistics for the paired Burst benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def _intervals(mask: np.ndarray) -> np.ndarray:
    """Convert a Boolean time grid to half-open sample intervals."""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return edges.reshape(-1, 2)


def _event_matches(truth: np.ndarray, detected: np.ndarray, minimum_iou: float):
    if not truth.size or not detected.size:
        return np.empty((0, 2), dtype=int)
    starts = np.maximum(truth[:, None, 0], detected[None, :, 0])
    stops = np.minimum(truth[:, None, 1], detected[None, :, 1])
    overlap = np.maximum(0, stops - starts)
    union = (truth[:, 1] - truth[:, 0])[:, None] + (detected[:, 1] - detected[:, 0])
    iou = overlap / (union - overlap)
    admissible = iou >= minimum_iou
    # One additional admissible match outweighs every possible IoU tie-break.
    weights = np.where(admissible, min(len(truth), len(detected)) + 1 + iou, 0.0)
    truth_index, detected_index = linear_sum_assignment(weights, maximize=True)
    keep = admissible[truth_index, detected_index]
    return np.column_stack((truth_index[keep], detected_index[keep]))


def score_comparison(truth, detected, valid, *, sfreq, minimum_iou):
    """Score events, timing, and occupancy on one half's common valid samples."""
    truth = truth & valid
    detected = detected & valid
    expected = _intervals(truth)
    predicted = _intervals(detected)
    matches = _event_matches(expected, predicted, minimum_iou)
    tp = len(matches)
    n_truth, n_detected = len(expected), len(predicted)
    valid_samples = int(valid.sum())
    true_occupancy = 100.0 * truth.sum() / valid_samples
    occupancy = 100.0 * detected.sum() / valid_samples
    scores = {
        "valid_samples": valid_samples,
        "tp": tp,
        "fp": n_detected - tp,
        "fn": n_truth - tp,
        "precision": tp / n_detected if n_detected else 0.0,
        "recall": tp / n_truth,
        "f1": 2 * tp / (n_truth + n_detected),
        "gt_occupancy_pct": true_occupancy,
        "detected_occupancy_pct": occupancy,
        "occupancy_bias_pp": occupancy - true_occupancy,
    }
    error = (predicted[matches[:, 1]] - expected[matches[:, 0]]) * (1_000.0 / sfreq)
    for key, values in zip(
        ("onset", "offset", "duration"),
        (error[:, 0], error[:, 1], error[:, 1] - error[:, 0]),
        strict=True,
    ):
        scores[f"{key}_bias_ms"] = float(values.mean()) if tp else np.nan
        scores[f"{key}_mae_ms"] = float(np.abs(values).mean()) if tp else np.nan
    return scores


def short_detection_count(mask, short_intervals):
    """Count each short injection once if an accepted sample overlaps it."""
    return sum(bool(mask[start:stop].any()) for start, stop in short_intervals)


def write_summaries(scores: pd.DataFrame, destination: Path) -> None:
    """Archive the paired differences and boxplot statistics used in the figure."""
    by_comparison = scores.pivot(
        index=["seed", "method"], columns="comparison", values="detected_occupancy_pct"
    )
    contrasts = pd.DataFrame(
        {
            "fixed_p75_change_pp": by_comparison["B"] - by_comparison["A"],
            "recalculated_p75_change_pp": by_comparison["C"] - by_comparison["A"],
        }
    )
    contrasts.to_csv(destination / "paired_occupancy.csv")
    metrics = (
        "f1",
        "duration_bias_ms",
        "short_threshold_only_n",
        "short_gated_n",
        "short_removed_n",
        "occupancy_bias_pp",
    )
    long = scores.melt(
        id_vars=["method", "comparison"],
        value_vars=metrics,
        var_name="metric",
        value_name="score",
    )
    summary = long.groupby(["method", "comparison", "metric"], sort=False)["score"].agg(
        n="count",
        median="median",
        q25=lambda data: data.quantile(0.25),
        q75=lambda data: data.quantile(0.75),
    )
    summary.to_csv(destination / "metric_summary.csv")
