"""One-dimensional interpolation on measured anchors and clean gap flanks."""

from __future__ import annotations

from hashlib import blake2b

import numpy as np


def interpolation_seed(*parts: object) -> int:
    payload = "\0".join(str(item) for item in (42, *parts)).encode("utf-8")
    return int.from_bytes(blake2b(payload, digest_size=8).digest(), "big")


def interp_linear_1d(coords, values, targets):
    rows = np.asarray(values)
    if rows.ndim == 1:
        return np.interp(targets, coords, rows)
    return np.stack([np.interp(targets, coords, row) for row in rows])


def interp_pchip_1d(coords, values, targets):
    from scipy.interpolate import PchipInterpolator

    return PchipInterpolator(coords, values, axis=-1, extrapolate=False)(targets)


def interp_empirical_residual_1d(
    coords, values, start, stop, donors, rng, *, group_size=None
):
    """Add a sampled, de-chorded donor segment to the gap's endpoint chord.

    Donor index pairs include both endpoints. Balanced spectral assignments
    preserve the original per-epoch/channel shuffle and arithmetic order.
    """
    values = np.asarray(values)
    rows = np.atleast_2d(values)

    def chord(left, right, targets):
        weight = (coords[targets] - coords[left]) / (coords[right] - coords[left])
        return (
            rows[:, left, None] + (rows[:, right, None] - rows[:, left, None]) * weight
        )

    residuals = []
    for left, right in donors:
        inside = np.arange(left + 1, right)
        residuals.append(rows[:, inside] - chord(left, right, inside))
    choices = 2 * len(residuals)
    if group_size is None:
        assignment = rng.integers(choices, size=len(rows))
    else:
        assignment = np.empty(len(rows), dtype=int)
        for first in range(0, len(rows), group_size):
            order = np.arange(group_size) % choices
            rng.shuffle(order)
            assignment[first : first + group_size] = order
    selected = np.stack(residuals, axis=1)[np.arange(len(rows)), assignment // 2]
    reflected = assignment % 2 == 1
    selected[reflected] = selected[reflected, ::-1]
    result = chord(start - 1, stop, np.arange(start, stop)) + selected
    return result[0] if values.ndim == 1 else result


class InvalidARSupport(ValueError):
    """The clean flanks do not support a stationary conditional draw."""


def _burg_order(flanks, order_cap):
    count = flanks.size
    variance = np.mean(flanks**2)
    forward, backward = flanks[:, 1:], flanks[:, :-1]
    coefficients = np.empty(0)
    best_score, best = np.inf, None
    for order in range(1, min(order_cap, flanks.shape[1] // 3) + 1):
        denominator = np.sum(forward**2 + backward**2)
        if denominator == 0:
            break
        reflection = 2 * np.sum(forward * backward) / denominator
        variance *= 1 - reflection**2
        if abs(reflection) >= 1 or not variance > 0:
            break
        coefficients = np.r_[coefficients - reflection * coefficients[::-1], reflection]
        score = (
            count * np.log(variance)
            + 2 * order
            + 2 * order * (order + 1) / (count - order - 1)
        )
        if score < best_score:
            best_score, best = score, (coefficients, variance)
        forward, backward = (
            (forward - reflection * backward)[:, 1:],
            (backward - reflection * forward)[:, :-1],
        )
    if best is None:
        raise InvalidARSupport(
            "No stationary AR order has positive innovation variance."
        )
    return best


def _conditional_bridge(coefficients, variance, left, right, length, rng):
    """Sample the exact Gaussian conditional given p observations at either end.

    In innovation coordinates, the conditional precision is A.T @ A / variance,
    where A convolves the missing samples with [1, -a1, ..., -ap]. Its symmetric
    Toeplitz bands give the same bridge as a dense covariance Schur complement
    with memory linear in gap length. Reversing the triangular solve yields the
    lower covariance-Cholesky draw in chronological order.
    """
    from scipy.linalg import cholesky_banded, cho_solve_banded, solve_banded
    from scipy.signal import lfilter

    order = len(coefficients)
    h = np.r_[1.0, -coefficients]
    known = np.r_[left[-order:], np.zeros(length), right[:order]]
    errors = lfilter(h, [1.0], known)[order:]
    rhs = -np.correlate(errors, h, "valid")
    width = min(order, length - 1)
    bands = np.zeros((width + 1, length))
    for lag in range(width + 1):
        bands[width - lag, lag:] = np.dot(h[lag:], h[: len(h) - lag])
    try:
        factor = cholesky_banded(bands)
        mean = cho_solve_banded((factor, False), rhs)
        z = rng.standard_normal(length)
        if width == 0:
            noise = z / factor[0]
        else:
            noise = solve_banded((0, width), factor, z[::-1])[::-1]
    except np.linalg.LinAlgError as exc:
        raise InvalidARSupport("Conditional AR covariance is singular.") from exc
    return mean + np.sqrt(variance) * noise


def interp_ar_conditional_1d(coords, values, start, stop, context, max_order, rng):
    """Fit a common linear trend and pooled Burg residuals on equal-length flanks."""
    values = np.asarray(values)
    if values.ndim == 2:
        return np.stack(
            [
                interp_ar_conditional_1d(
                    coords, row, start, stop, context, max_order, rng
                )
                for row in values
            ]
        )
    indices = np.r_[start - context : start, stop : stop + context]
    observed = values[indices]
    x = coords[indices]
    x_mean, y_mean = x.mean(), observed.mean()
    centered = x - x_mean
    slope = np.dot(centered, observed - y_mean) / np.dot(centered, centered)
    residuals = observed - (y_mean + slope * centered)
    baseline = y_mean + slope * (coords[start:stop] - x_mean)
    if np.max(np.abs(residuals)) <= 32 * np.finfo(float).eps * np.max(np.abs(observed)):
        return baseline
    flanks = residuals.reshape(2, context)
    coefficients, variance = _burg_order(flanks, max_order)
    return baseline + _conditional_bridge(
        coefficients, variance, *flanks, stop - start, rng
    )
