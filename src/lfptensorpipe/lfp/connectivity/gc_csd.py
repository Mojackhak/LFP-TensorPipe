"""CSD-domain Log-Euclidean HPD reconstruction and state-space Granger causality.

This module provides a self-contained Barnett & Seth (2015) state-space
Granger causality solver operating on 2x2 Hermitian cross-spectral density (CSD)
matrices, together with Log-Euclidean Hermitian Positive-Definite (HPD)
interpolation (Arsigny et al., 2006) across strictly interior notch gaps.

References
----------
- Barnett, L., & Seth, A. K. (2015). Granger causality for state-space models.
  Physical Review E, 91, 040101(R).
- Whittle, P. (1963). On the fitting of multivariate autoregressions, and the
  approximate canonical factorization of a spectral density matrix. Biometrika,
  50(1-2), 129-134.
- Arsigny, V., Fillard, P., Pennec, X., & Ayache, N. (2006). Log-Euclidean
  metrics for fast and simple calculus on diffusion tensors. Magnetic Resonance
  in Medicine, 56(2), 411-421.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from lfptensorpipe.lfp.interp.freq import interior_gaps
from lfptensorpipe.lfp.interp.methods import interp_pchip_1d

TRGC_NOTCH_HANDLING_SEMANTICS = "csd_log_euclidean_hpd"

TRGC_NOTCH_HANDLING = {
    "linear": TRGC_NOTCH_HANDLING_SEMANTICS,
    "pchip": "csd_log_euclidean_pchip_hpd",
    "coherency_unwrap": "csd_coherency_unwrap_hpd",
}

_HPD_EIGENVALUE_EPS = 1e-12


def _hermitian_2x2_log(matrices: np.ndarray, *, eps: float = _HPD_EIGENVALUE_EPS) -> np.ndarray:
    """Compute matrix logarithm of batched 2x2 Hermitian positive-definite matrices."""
    herm = 0.5 * (matrices + np.conj(np.swapaxes(matrices, -1, -2)))
    eigvals, eigvecs = np.linalg.eigh(herm)
    trace = np.maximum(eigvals[..., 0] + eigvals[..., 1], 0.0)
    floor = np.maximum(float(eps) * trace, np.finfo(np.float64).tiny)
    eigvals_safe = np.maximum(eigvals, floor[..., np.newaxis])
    log_m = (eigvecs * np.log(eigvals_safe)[..., np.newaxis, :]) @ np.conj(
        np.swapaxes(eigvecs, -1, -2)
    )
    return 0.5 * (log_m + np.conj(np.swapaxes(log_m, -1, -2)))


def _hermitian_2x2_exp(matrices: np.ndarray) -> np.ndarray:
    """Compute matrix exponential of batched 2x2 Hermitian matrices."""
    herm = 0.5 * (matrices + np.conj(np.swapaxes(matrices, -1, -2)))
    eigvals, eigvecs = np.linalg.eigh(herm)
    exp_m = (eigvecs * np.exp(eigvals)[..., np.newaxis, :]) @ np.conj(
        np.swapaxes(eigvecs, -1, -2)
    )
    exp_m = 0.5 * (exp_m + np.conj(np.swapaxes(exp_m, -1, -2)))
    exp_m[..., 0, 0] = np.real(exp_m[..., 0, 0])
    exp_m[..., 1, 1] = np.real(exp_m[..., 1, 1])
    return exp_m


def _coherency_gap(anchors, freqs, donors, left, right, weights, eps):
    diagonal = np.diagonal(anchors, axis1=-2, axis2=-1).real
    if not np.all(np.isfinite(anchors)) or np.any(diagonal <= 0):
        raise ValueError(
            "Coherency reconstruction requires finite CSD donors with positive auto-power."
        )
    safe = _hermitian_2x2_exp(_hermitian_2x2_log(anchors, eps=eps))
    xx, yy = safe[..., 0, 0].real, safe[..., 1, 1].real
    kappa = safe[..., 0, 1] / (np.sqrt(xx) * np.sqrt(yy))
    rho = np.minimum(np.abs(kappa), 1.0 - eps)
    phase = np.angle(kappa)
    i = int(np.searchsorted(donors, left))
    j = i + 1
    span = freqs[right] - freqs[left]

    def principal(delta):
        return np.angle(np.exp(1j * delta))

    d0 = principal(phase[..., j] - phase[..., i])
    turn = np.zeros_like(d0)
    ambiguous = np.zeros(d0.shape, dtype=bool)
    assigned = np.zeros(d0.shape, dtype=bool)
    for a, b in ((i - 1, i), (j, j + 1)):
        if a < 0 or b >= len(donors):
            continue
        step = freqs[donors[b]] - freqs[donors[a]]
        prediction = principal(phase[..., b] - phase[..., a]) * span / step
        q = (prediction - d0) / (2 * np.pi)
        nearest = np.rint(q)
        tied = np.isclose(
            np.abs(q - nearest), 0.5, rtol=0.0, atol=8 * np.finfo(float).eps
        )
        usable = (rho[..., a] > 0) & (rho[..., b] > 0)
        ambiguous |= usable & (tied | (assigned & (turn != nearest)))
        turn = np.where(usable, nearest, turn)
        assigned |= usable
    delta = d0 + 2 * np.pi * np.where(ambiguous, 0, turn)
    both = (rho[..., i] > 0) & (rho[..., j] > 0)
    origin = np.where(rho[..., i] > 0, phase[..., i], phase[..., j])
    angle = origin[..., None] + np.where(both, delta, 0.0)[..., None] * weights

    def lerp(values):
        return (
            values[..., i, None]
            + (values[..., j, None] - values[..., i, None]) * weights
        )

    ax, ay = np.exp(lerp(np.log(xx))), np.exp(lerp(np.log(yy)))
    xy = np.tanh(lerp(np.arctanh(rho))) * np.sqrt(ax) * np.sqrt(ay) * np.exp(1j * angle)
    result = np.empty((*xy.shape, 2, 2), complex)
    result[..., 0, 0], result[..., 1, 1] = ax, ay
    result[..., 0, 1], result[..., 1, 0] = xy, xy.conj()
    return result


def reconstruct_csd_log_euclidean_hpd(
    csd_clean, freqs_full, clean_mask, *, eps=_HPD_EIGENVALUE_EPS
):
    """Reconstruct notch bins by the original log-Euclidean linear geodesic."""
    return reconstruct_csd_hpd(
        csd_clean, freqs_full, clean_mask, method="linear", eps=eps
    )


def reconstruct_csd_hpd(
    csd_clean: np.ndarray,
    freqs_full: np.ndarray,
    clean_mask: np.ndarray,
    *,
    method: str,
    eps: float = _HPD_EIGENVALUE_EPS,
) -> np.ndarray:
    """Reconstruct missing strictly-interior notch bins in 2x2 CSD matrices.

    Parameters
    ----------
    csd_clean : ndarray, shape (*batch, n_clean, 2, 2)
        Complex Hermitian CSD matrices evaluated on ``freqs_full[clean_mask]``.
    freqs_full : ndarray, shape (n_full,)
        Uniformly increasing target frequency grid in Hz.
    clean_mask : ndarray of bool, shape (n_full,)
        Boolean mask where ``True`` marks retained clean bins and ``False``
        marks missing notch bins to reconstruct. Both endpoints must be clean.
    method : str
        Log-Euclidean linear, Log-Euclidean PCHIP, or coherency phase reconstruction
        selected by the canonical linear, pchip, or coherency_unwrap identifier.
    eps : float
        Relative lower floor applied to eigenvalues before taking the matrix log.

    Returns
    -------
    csd_full : ndarray, shape (*batch, n_full, 2, 2)
        Reconstructed complex Hermitian CSD matrices on ``freqs_full`` with
        clean bins copied verbatim and each missing bin reconstructed by the selected HPD method.
    """
    freqs_arr = np.asarray(freqs_full, dtype=float).ravel()
    mask_arr = np.asarray(clean_mask, dtype=bool).ravel()
    if freqs_arr.ndim != 1 or freqs_arr.size < 2:
        raise ValueError("freqs_full must be a 1D array with at least 2 entries.")
    if mask_arr.shape != freqs_arr.shape:
        raise ValueError("clean_mask must match freqs_full shape.")
    if not bool(mask_arr[0]) or not bool(mask_arr[-1]):
        raise ValueError(
            "TRGC CSD reconstruction requires clean anchor bins at both frequency-grid boundaries."
        )

    csd_arr = np.asarray(csd_clean, dtype=np.complex128)
    n_clean = int(np.sum(mask_arr))
    if csd_arr.ndim < 3 or csd_arr.shape[-2:] != (2, 2) or csd_arr.shape[-3] != n_clean:
        raise ValueError(
            f"Expected csd_clean shape (*batch, {n_clean}, 2, 2), got {csd_arr.shape}."
        )

    if method not in TRGC_NOTCH_HANDLING:
        raise ValueError(f"Unsupported TRGC notch interpolation method: {method}")
    if n_clean == freqs_arr.size:
        return csd_arr.copy()

    batch_shape = csd_arr.shape[:-3]
    csd_full = np.empty((*batch_shape, freqs_arr.size, 2, 2), dtype=np.complex128)
    csd_full[..., mask_arr, :, :] = csd_arr

    for start, stop, donors in interior_gaps(mask_arr):
        end = stop - 1
        left_idx = start - 1
        right_idx = end + 1
        f_left = float(freqs_arr[left_idx])
        f_right = float(freqs_arr[right_idx])
        span = f_right - f_left
        if span <= 0.0:
            raise ValueError("freqs_full must be strictly increasing.")

        weights = (freqs_arr[start : end + 1] - f_left) / span
        if method == "coherency_unwrap":
            csd_full[..., start:stop, :, :] = _coherency_gap(
                csd_full[..., donors, :, :],
                freqs_arr,
                donors,
                left_idx,
                right_idx,
                weights,
                eps,
            )
            continue
        if method == "pchip":
            logs = _hermitian_2x2_log(csd_full[..., donors, :, :], eps=eps)
            entries = np.stack(
                (
                    logs[..., 0, 0].real,
                    logs[..., 1, 1].real,
                    logs[..., 0, 1].real,
                    logs[..., 0, 1].imag,
                ),
                axis=-2,
            )
            vals = interp_pchip_1d(freqs_arr[donors], entries, freqs_arr[start:stop])
            log_gap = np.empty((*batch_shape, stop - start, 2, 2), complex)
            log_gap[..., 0, 0], log_gap[..., 1, 1] = vals[..., 0, :], vals[..., 1, :]
            log_gap[..., 0, 1] = vals[..., 2, :] + 1j * vals[..., 3, :]
            log_gap[..., 1, 0] = log_gap[..., 0, 1].conj()
            csd_full[..., start:stop, :, :] = _hermitian_2x2_exp(log_gap)
            continue
        log_left = _hermitian_2x2_log(csd_full[..., left_idx, :, :], eps=eps)
        log_right = _hermitian_2x2_log(csd_full[..., right_idx, :, :], eps=eps)

        w_view = weights.reshape((1,) * len(batch_shape) + (weights.size, 1, 1))
        log_gap = (1.0 - w_view) * log_left[..., np.newaxis, :, :] + w_view * log_right[
            ..., np.newaxis, :, :
        ]
        csd_full[..., start : end + 1, :, :] = _hermitian_2x2_exp(log_gap)

    return csd_full


def _compute_autocov_from_csd(csd: np.ndarray, *, n_lags: int) -> np.ndarray:
    """Compute real autocovariance lags 0..n_lags from uniform-grid CSD."""
    n_freqs = int(csd.shape[1])
    freq_res = 2 * (n_freqs - 1)
    if int(n_lags) >= freq_res:
        raise ValueError(
            f"the number of lags {int(n_lags)} must be less than double the "
            f"frequency resolution {freq_res}"
        )

    circular_shifted = np.concatenate(
        [np.flip(np.conj(csd[:, 1:, :, :]), axis=1), csd[:, :-1, :, :]],
        axis=1,
    )
    ifft_shifted = np.fft.ifft(circular_shifted, n=freq_res, axis=1)
    lags = ifft_shifted[:, : int(n_lags) + 1, :, :]

    signs = np.ones(int(n_lags) + 1, dtype=np.float64)
    signs[1::2] = -1.0
    return np.real(signs[np.newaxis, :, np.newaxis, np.newaxis] * lags)


def _whittle_lwr_recursion(autocov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve block Yule-Walker equations via Whittle's LWR recursion."""
    n_times = int(autocov.shape[0])
    n_lags = int(autocov.shape[1]) - 1
    n_signals = int(autocov.shape[2])
    qn = n_signals * n_lags

    if np.any(np.linalg.det(autocov[:, 0]) == 0):
        raise RuntimeError(
            "the autocovariance matrix is singular; check if your data is rank "
            "deficient"
        )

    cov = autocov[:, 0, :, :]
    g_f = np.reshape(
        autocov[:, 1:, :, :].transpose(0, 3, 1, 2),
        (n_times, qn, n_signals),
        order="F",
    )
    g_b = np.reshape(
        np.flip(autocov[:, 1:, :, :], 1).transpose(0, 3, 2, 1),
        (n_times, n_signals, qn),
        order="F",
    ).transpose(0, 2, 1)

    a_f = np.zeros((n_times, n_signals, qn), dtype=np.float64)
    a_b = np.zeros((n_times, n_signals, qn), dtype=np.float64)

    k = 1
    r = n_lags - k
    k_f = np.arange(k * n_signals)
    k_b = np.arange(r * n_signals, qn)

    try:
        a_f[:, :, k_f] = np.linalg.solve(
            cov, g_b[:, k_b, :].transpose(0, 2, 1)
        ).transpose(0, 2, 1)
        a_b[:, :, k_b] = np.linalg.solve(
            cov, g_f[:, k_f, :].transpose(0, 2, 1)
        ).transpose(0, 2, 1)

        for k in range(2, n_lags + 1):
            var_a = g_b[:, (r - 1) * n_signals : r * n_signals, :] - (
                a_f[:, :, k_f] @ g_b[:, k_b, :]
            )
            var_b = cov - (a_b[:, :, k_b] @ g_b[:, k_b, :])
            aa_f = np.linalg.solve(var_b, var_a.transpose(0, 2, 1)).transpose(0, 2, 1)

            var_a = g_f[:, (k - 1) * n_signals : k * n_signals, :] - (
                a_b[:, :, k_b] @ g_f[:, k_f, :]
            )
            var_b = cov - (a_f[:, :, k_f] @ g_f[:, k_f, :])
            aa_b = np.linalg.solve(var_b, var_a.transpose(0, 2, 1)).transpose(0, 2, 1)

            a_f_prev = a_f[:, :, k_f]
            a_b_prev = a_b[:, :, k_b]

            r = n_lags - k
            k_f = np.arange(k * n_signals)
            k_b = np.arange(r * n_signals, qn)

            a_f[:, :, k_f] = np.concatenate((a_f_prev - (aa_f @ a_b_prev), aa_f), axis=2)
            a_b[:, :, k_b] = np.concatenate((aa_b, a_b_prev - (aa_b @ a_f_prev)), axis=2)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(
            "the autocovariance matrix is singular; check if your data is rank "
            "deficient"
        ) from exc

    v_res = cov - (a_f @ g_f)
    a_f_4d = np.reshape(a_f, (n_times, n_signals, n_signals, n_lags), order="F")

    if not np.isfinite(a_f_4d).all():
        raise RuntimeError(
            "at least one VAR model coefficient is infinite or NaN; check the data "
            "you are using"
        )

    try:
        np.linalg.cholesky(v_res)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(
            "the covariance matrix of the residuals is not positive-definite"
        ) from exc

    return a_f_4d, v_res


def state_space_gc_from_csd(
    csd: np.ndarray,
    *,
    n_lags: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute bidirectional spectral GC from 2x2 uniform-grid CSD matrices.

    For a full VAR(p) innovations-form state-space model with companion
    transition matrix A, observation matrix C = [A_1, ..., A_p], and Kalman
    gain K = [I_2; 0; ...; 0], the Barnett & Seth (2015) transfer function
    ``H(z) = I_2 + C (z I_{2p} - A)^{-1} K`` satisfies the exact algebraic
    identity ``H(z) = (I_2 - sum_{k=1}^p A_k z^{-k})^{-1}`` for
    ``z = exp(-i * pi * linspace(0, 1, n_freqs))``.

    Parameters
    ----------
    csd : ndarray, shape (n_times, n_freqs, 2, 2)
        Uniformly sampled 2x2 Hermitian CSD matrices for signal pair ``(0, 1)``.
    n_lags : int
        Autoregressive model order (must satisfy ``1 <= n_lags < 2 * (n_freqs - 1)``).

    Returns
    -------
    gc_0_to_1 : ndarray, shape (n_times, n_freqs)
        Spectral Granger causality from signal 0 to signal 1.
    gc_1_to_0 : ndarray, shape (n_times, n_freqs)
        Spectral Granger causality from signal 1 to signal 0.
    """
    csd_arr = np.asarray(csd, dtype=np.complex128)
    if csd_arr.ndim != 4 or csd_arr.shape[2:] != (2, 2):
        raise ValueError(f"Expected csd shape (n_times, n_freqs, 2, 2), got {csd_arr.shape}.")
    n_lags_int = int(n_lags)
    if n_lags_int < 1:
        raise ValueError(f"n_lags must be >= 1, got {n_lags_int}.")

    n_freqs = csd_arr.shape[1]
    autocov = _compute_autocov_from_csd(csd_arr, n_lags=n_lags_int)
    a_f_4d, v_res = _whittle_lwr_recursion(autocov)

    # Evaluate A(z) = I_2 - sum_{k=1}^p A_k * z^{-k} at z_f = exp(-i * pi * f / (n_freqs - 1)).
    # In a_f_4d (shape: n_times, 2, 2, n_lags), index k corresponds to lag (k + 1).
    omegas = np.pi * np.linspace(0.0, 1.0, n_freqs)
    lags = np.arange(1, n_lags_int + 1, dtype=np.float64)
    z_inv_pows = np.exp(1j * np.outer(omegas, lags))  # (n_freqs, n_lags)

    # a_poly shape: (n_freqs, n_times, 2, 2)
    a_poly = np.eye(2, dtype=np.complex128)[np.newaxis, np.newaxis, :, :] - np.einsum(
        "fk,tijk->ftij", z_inv_pows, a_f_4d
    )
    # Exact closed-form 2x2 matrix inverse H = A(z)^{-1}.
    det = a_poly[..., 0, 0] * a_poly[..., 1, 1] - a_poly[..., 0, 1] * a_poly[..., 1, 0]
    h_tf = np.empty_like(a_poly)
    h_tf[..., 0, 0] = a_poly[..., 1, 1] / det
    h_tf[..., 1, 1] = a_poly[..., 0, 0] / det
    h_tf[..., 0, 1] = -a_poly[..., 0, 1] / det
    h_tf[..., 1, 0] = -a_poly[..., 1, 0] / det

    # Spectral matrix S(f) = H(f) V H(f)^H (Barnett & Seth 2015, Eq. 6).
    chol_v = np.linalg.cholesky(v_res)  # (n_times, 2, 2)
    hv = h_tf @ chol_v[np.newaxis, :, :, :]  # (n_freqs, n_times, 2, 2)
    s_diag_0 = np.real(hv[..., 0, 0] * np.conj(hv[..., 0, 0]) + hv[..., 0, 1] * np.conj(hv[..., 0, 1]))
    s_diag_1 = np.real(hv[..., 1, 0] * np.conj(hv[..., 1, 0]) + hv[..., 1, 1] * np.conj(hv[..., 1, 1]))

    # Partial residual variances V_{00|1} and V_{11|0} (Eq. 11).
    v00 = v_res[:, 0, 0]
    v11 = v_res[:, 1, 1]
    v01 = v_res[:, 0, 1]
    v10 = v_res[:, 1, 0]
    v_0_given_1 = v00 - (v01 * v10) / v11  # (n_times,)
    v_1_given_0 = v11 - (v10 * v01) / v00  # (n_times,)

    # Seed=0 -> Target=1 uses H[1, 0] and V_{00|1}; Seed=1 -> Target=0 uses H[0, 1] and V_{11|0}.
    hvh_0_to_1 = (np.abs(h_tf[..., 1, 0]) ** 2) * v_0_given_1[np.newaxis, :]
    hvh_1_to_0 = (np.abs(h_tf[..., 0, 1]) ** 2) * v_1_given_0[np.newaxis, :]

    gc_0_to_1 = np.real(np.log(s_diag_1) - np.log(s_diag_1 - hvh_0_to_1)).T
    gc_1_to_0 = np.real(np.log(s_diag_0) - np.log(s_diag_0 - hvh_1_to_0)).T
    return np.asarray(gc_0_to_1, dtype=np.float64), np.asarray(gc_1_to_0, dtype=np.float64)


def _create_smoothing_kernel(
    *,
    sm_times_s: float,
    sm_freqs: int,
    sfreq: float,
    decim: int,
    sm_kernel: str,
) -> np.ndarray | None:
    """Build optional 2D (freq, time) CSD smoothing kernel matching MNE-Connectivity."""
    sm_times_samp = int(np.round(float(sm_times_s) * float(sfreq)))
    sm_times_samp = max(int(np.round(sm_times_samp / int(decim))), 1)
    sm_freqs_samp = int(np.round(max(int(sm_freqs), 1)))
    if sm_times_samp == 1 and sm_freqs_samp == 1:
        return None
    if sm_kernel == "square":
        return np.full(
            (sm_freqs_samp, sm_times_samp),
            1.0 / (sm_freqs_samp * sm_times_samp),
            dtype=np.float64,
        )
    if sm_kernel == "hanning":
        if 2 in (sm_times_samp, sm_freqs_samp):
            raise ValueError("A Hann smoothing window of two samples has zero total weight.")
        hann_t = np.hanning(sm_times_samp)
        hann_f = np.hanning(sm_freqs_samp)
        kernel = np.outer(hann_f, hann_t)
        return kernel / np.sum(kernel)
    raise ValueError(f"Unsupported sm_kernel: {sm_kernel!r}.")


def compute_pairwise_gc_time_from_epochs(
    epochs_data: np.ndarray,
    *,
    sfreq: float,
    freqs: np.ndarray,
    n_cycles: np.ndarray,
    seeds_idx: Sequence[int] | np.ndarray,
    targets_idx: Sequence[int] | np.ndarray,
    spectral_mode: str,
    gc_n_lags: int,
    padding_s: float = 0.0,
    decim: int = 1,
    mt_bandwidth: float = 4.0,
    sm_times: float = 0.0,
    sm_freqs: int = 1,
    sm_kernel: str = "hanning",
    clean_mask: np.ndarray | None = None,
    notch_interp_method: str = "linear",
) -> np.ndarray:
    """Compute time-resolved pairwise spectral GC with optional CSD notch reconstruction.

    Parameters
    ----------
    epochs_data : ndarray, shape (n_epochs, n_channels, n_samples)
        Windowed signal epochs (already time-reversed when computing ``gc_tr``).
    sfreq : float
        Sampling frequency in Hz.
    freqs : ndarray, shape (n_freqs,)
        Uniformly spaced frequency grid in Hz.
    n_cycles : ndarray, shape (n_freqs,)
        Cycle count per frequency on ``freqs``.
    seeds_idx, targets_idx : sequence of int
        Directed pair indices (length ``n_pairs``) indexing axis 1 of ``epochs_data``.
    spectral_mode : {'cwt_morlet', 'multitaper'}
        Time-frequency decomposition backend.
    gc_n_lags : int
        VAR model order for state-space GC.
    padding_s : float
        Edge crop duration in seconds on each side after TFR (matching MNE-Connectivity).
    decim : int
        Internal TFR decimation factor.
    mt_bandwidth : float
        Multitaper time-bandwidth product (defaults to 4.0 if falsy).
    sm_times, sm_freqs, sm_kernel
        Optional CSD smoothing parameters matching MNE-Connectivity.
    clean_mask : ndarray of bool, shape (n_freqs,) | None
        Optional mask marking clean bins (``True``) vs notch bins to reconstruct
        (``False``). When ``None`` or all ``True``, no interpolation is performed.

    Returns
    -------
    scores : ndarray, shape (n_epochs, n_pairs, n_freqs)
        Pairwise spectral Granger causality matching MNE-Connectivity's layout.
    """
    from mne.time_frequency import tfr_array_morlet, tfr_array_multitaper
    from mne.time_frequency.multitaper import dpss_windows
    from scipy.signal import fftconvolve

    data = np.ascontiguousarray(epochs_data, dtype=np.float64)
    if data.ndim != 3:
        raise ValueError(f"Expected epochs_data shape (n_epochs, n_ch, n_samples), got {data.shape}.")
    n_epochs, _n_channels, n_samples = data.shape

    freqs_arr = np.asarray(freqs, dtype=np.float64).ravel()
    n_cycles_arr = np.asarray(n_cycles, dtype=np.float64).ravel()
    if n_cycles_arr.shape != freqs_arr.shape:
        raise ValueError("n_cycles must match freqs shape.")

    seeds = np.asarray(seeds_idx, dtype=int).ravel()
    targets = np.asarray(targets_idx, dtype=int).ravel()
    if seeds.shape != targets.shape or seeds.size == 0:
        raise ValueError("seeds_idx and targets_idx must be non-empty 1D arrays of equal length.")
    n_pairs = int(seeds.size)

    if clean_mask is None:
        mask_arr = np.ones(freqs_arr.size, dtype=bool)
    else:
        mask_arr = np.asarray(clean_mask, dtype=bool).ravel()
        if mask_arr.shape != freqs_arr.shape:
            raise ValueError("clean_mask must match freqs shape.")
    has_missing = not bool(np.all(mask_arr))
    if has_missing and (not bool(mask_arr[0]) or not bool(mask_arr[-1])):
        raise ValueError(
            "TRGC CSD reconstruction requires clean anchor bins at both ends of the group grid."
        )

    freqs_clean = freqs_arr[mask_arr]
    n_cycles_clean = n_cycles_arr[mask_arr]

    unique_channels = np.unique(np.concatenate([seeds, targets]))
    ch_to_local = {int(ch): idx for idx, ch in enumerate(unique_channels.tolist())}
    data_use = data[:, unique_channels, :]

    mode_norm = str(spectral_mode).strip().lower()
    if mode_norm not in {"cwt_morlet", "multitaper"}:
        raise ValueError(f"Unsupported spectral_mode: {spectral_mode!r}.")

    weights: np.ndarray | None = None
    if mode_norm == "cwt_morlet":
        # Match mne_connectivity.spectral_connectivity_time (zero_mean=False).
        tfr = tfr_array_morlet(
            data_use,
            float(sfreq),
            freqs_clean,
            n_cycles=n_cycles_clean,
            output="complex",
            decim=int(decim),
            zero_mean=False,
            n_jobs=1,
            verbose=False,
        )
        # Shape -> (n_epochs, n_use_ch, 1, n_clean, n_t_decim)
        tfr = tfr[:, :, np.newaxis, :, :]
    else:
        mt_bw_use = float(mt_bandwidth) if mt_bandwidth else 4.0
        tfr = tfr_array_multitaper(
            data_use,
            float(sfreq),
            freqs_clean,
            n_cycles=n_cycles_clean,
            time_bandwidth=mt_bw_use,
            output="complex",
            decim=int(decim),
            n_jobs=1,
            verbose=False,
        )
        # Shape: (n_epochs, n_use_ch, n_tapers, n_clean, n_t_decim)
        n_tapers = int(tfr.shape[2])
        half_nbw = mt_bw_use / 2.0
        weights = np.zeros((n_tapers, freqs_clean.size), dtype=np.float64)
        for idx, (freq_hz, n_cyc) in enumerate(
            zip(freqs_clean.tolist(), n_cycles_clean.tolist(), strict=False)
        ):
            win_len = np.arange(0.0, float(n_cyc) / float(freq_hz), 1.0 / float(sfreq)).shape[0]
            _, eigvals = dpss_windows(win_len, half_nbw, n_tapers, sym=False)
            weights[:, idx] = np.sqrt(eigvals)

    if padding_s:
        if padding_s < 0.0:
            raise ValueError(f"padding_s cannot be negative, got {padding_s}.")
        if padding_s >= n_samples / float(sfreq) / 2.0:
            raise ValueError(
                f"padding_s cannot be larger than half of epoch length, got {padding_s}."
            )
        pad_idx = int(np.floor(float(padding_s) * float(sfreq) / int(decim)))
        if pad_idx > 0:
            tfr = tfr[..., pad_idx:-pad_idx]

    kernel = _create_smoothing_kernel(
        sm_times_s=float(sm_times),
        sm_freqs=int(sm_freqs),
        sfreq=float(sfreq),
        decim=int(decim),
        sm_kernel=str(sm_kernel),
    )

    def _pair_csd_element(w_x: np.ndarray, w_y: np.ndarray) -> np.ndarray:
        """Compute time-averaged CSD element (n_epochs, n_clean) matching MNE."""
        if weights is not None:
            w_view = weights[np.newaxis, :, :, np.newaxis]
            s_xy = np.sum((w_view * w_x) * np.conj(w_view * w_y), axis=1)
            denom = np.sum(weights * weights, axis=0)[np.newaxis, :, np.newaxis]
            s_xy = s_xy * (2.0 / denom)
        else:
            s_xy = np.squeeze(w_x * np.conj(w_y), axis=1)
        if kernel is not None:
            smoothed = np.empty_like(s_xy)
            for ep_idx in range(n_epochs):
                smoothed[ep_idx] = fftconvolve(s_xy[ep_idx], kernel, mode="same")
            s_xy = smoothed
        return np.mean(s_xy, axis=-1)

    # Compute auto-spectra once per unique channel.
    auto_csd: dict[int, np.ndarray] = {}
    for ch_local in range(unique_channels.size):
        w_ch = tfr[:, ch_local, :, :, :]
        auto_csd[ch_local] = np.real(_pair_csd_element(w_ch, w_ch)).astype(np.complex128)

    # Deduplicate unordered channel pairs so reciprocal directed pairs share one LWR+H solve.
    unordered_pairs: list[tuple[int, int]] = []
    unordered_to_idx: dict[tuple[int, int], int] = {}
    for s_ch, t_ch in zip(seeds.tolist(), targets.tolist(), strict=False):
        key = (s_ch, t_ch) if s_ch < t_ch else (t_ch, s_ch)
        if key not in unordered_to_idx:
            unordered_to_idx[key] = len(unordered_pairs)
            unordered_pairs.append(key)

    gc_by_directed: dict[tuple[int, int], np.ndarray] = {}
    for a_ch, b_ch in unordered_pairs:
        a_local = ch_to_local[a_ch]
        b_local = ch_to_local[b_ch]
        s_aa = auto_csd[a_local]
        s_bb = auto_csd[b_local]
        s_ab = _pair_csd_element(tfr[:, a_local, :, :, :], tfr[:, b_local, :, :, :])

        csd_clean = np.empty((n_epochs, freqs_clean.size, 2, 2), dtype=np.complex128)
        csd_clean[:, :, 0, 0] = s_aa
        csd_clean[:, :, 1, 1] = s_bb
        csd_clean[:, :, 0, 1] = s_ab
        csd_clean[:, :, 1, 0] = np.conj(s_ab)

        csd_uniform = csd_clean
        if has_missing:
            try:
                csd_uniform = reconstruct_csd_hpd(
                    csd_clean, freqs_arr, mask_arr, method=notch_interp_method
                )
            except ValueError as exc:
                raise ValueError(
                    f"TRGC pair {(a_ch, b_ch)}, group {freqs_arr[0]:g}–{freqs_arr[-1]:g} Hz: {exc}"
                ) from exc
        gc_a_to_b, gc_b_to_a = state_space_gc_from_csd(csd_uniform, n_lags=int(gc_n_lags))
        gc_by_directed[(a_ch, b_ch)] = gc_a_to_b
        gc_by_directed[(b_ch, a_ch)] = gc_b_to_a

    scores = np.empty((n_epochs, n_pairs, freqs_arr.size), dtype=np.float64)
    for pair_idx, (s_ch, t_ch) in enumerate(zip(seeds.tolist(), targets.tolist(), strict=False)):
        scores[:, pair_idx, :] = gc_by_directed[(s_ch, t_ch)]
    return scores


__all__ = [
    "TRGC_NOTCH_HANDLING_SEMANTICS",
    "compute_pairwise_gc_time_from_epochs",
    "reconstruct_csd_log_euclidean_hpd",
    "reconstruct_csd_hpd",
    "state_space_gc_from_csd",
]
