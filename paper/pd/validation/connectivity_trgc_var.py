"""Check TRGC against bivariate VAR(1) spectra derived without fitting a GC model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat
from scipy.linalg import solve_discrete_lyapunov

from lfptensorpipe.lfp.connectivity.lag import gc_order_for_lag
from paper.pd.validation.connectivity_trgc import (
    TARGET_LAG_MS,
    _contrast,
    _state_space,
    compute_fieldtrip,
)

SFREQ = 500
FREQS = np.fft.rfftfreq(SFREQ, d=1 / SFREQ)
Z = np.exp(-2j * np.pi * FREQS / SFREQ)
SCORE = (FREQS >= 2) & (FREQS <= 95)
SEEDS = range(1, 21)
FORWARD = np.array([[0.55, 0.0], [0.40, 0.30]])
MODELS = {
    "uncoupled": np.diag([0.55, 0.30]),
    "a_to_b": FORWARD,
    "b_to_a": FORWARD[::-1, ::-1],
    "feedback": np.array([[0.55, -0.20], [0.40, 0.30]]),
}


def _spectrum(a, noise):
    transfer = np.linalg.inv(np.eye(2) - Z[:, None, None] * a)
    return transfer @ noise @ transfer.conj().swapaxes(-1, -2)


def _net_gc(a, noise):
    """Bivariate Geweke GC for VAR(1), allowing correlated reverse innovations."""

    def direction(source, target):
        # The transfer determinant cancels from the full/intrinsic power ratio.
        cross = a[target, source]
        pole = a[source, source] - cross * noise[source, target] / noise[target, target]
        gain = np.linalg.det(noise) * (cross / noise[target, target]) ** 2
        return np.log1p(gain / np.abs(1 - pole * Z) ** 2)

    return direction(0, 1) - direction(1, 0)


def _reference(a):
    """Use the stationary covariance to reverse time (Winkler et al., Eqs. 27–29)."""
    noise = np.eye(2)
    cov = solve_discrete_lyapunov(a, noise)
    backward = cov @ a.T @ np.linalg.inv(cov)
    residual = cov - backward @ cov @ backward.T
    csd = _spectrum(a, noise)
    np.testing.assert_allclose(
        _spectrum(backward, residual), csd.conj(), atol=1e-12, rtol=0
    )
    truth = _net_gc(a, noise) - _net_gc(backward, residual)
    # The full-band difference cancels the two univariate prediction errors.
    np.testing.assert_allclose(
        np.trapezoid(truth, FREQS) / FREQS[-1],
        np.log(residual[1, 1] / residual[0, 0]),
        atol=1e-12,
        rtol=0,
    )
    return truth, cov, csd


def _sample_csds(a, cov):
    """Generate paired stationary records, then average tapered outer products."""
    signals = np.empty((len(SEEDS), 120 * SFREQ, 2))
    initial = np.linalg.cholesky(cov)
    for record, seed in zip(signals, SEEDS, strict=True):
        rng = np.random.default_rng(seed)
        record[0] = initial @ rng.standard_normal(2)
        record[1:] = rng.standard_normal(record[1:].shape)
    for t in range(1, signals.shape[1]):
        signals[:, t] += signals[:, t - 1] @ a.T

    def welch(records):
        windows = np.lib.stride_tricks.sliding_window_view(records, SFREQ, axis=1)
        windows = windows[:, :: SFREQ // 2]
        taper = np.hanning(SFREQ)
        coeff = np.fft.rfft(windows * taper, axis=-1)
        return np.einsum("swif,swjf->sfij", coeff, coeff.conj()) / (
            windows.shape[1] * (taper @ taper)
        )

    return np.stack([welch(signals), welch(signals[:, ::-1])])


def _wilson(csds, fieldtrip_root):
    """Reuse the C1 MATLAB driver, with the spectra batched over realizations."""
    with TemporaryDirectory(prefix="lfptp-var-") as tmp:
        output = Path(tmp)
        data, work = output / "data", output / "work"
        data.mkdir()
        work.mkdir()
        indices = np.arange(1, len(FREQS) + 1)
        name = "var"
        plan = {
            "settings": [{"name": name, "centers": list(range(len(SEEDS) + 1))}],
            "record_names": list(csds),
        }
        (data / "trgc_run.json").write_text(json.dumps(plan), encoding="utf-8")
        for case, csd in csds.items():
            group = dict(
                fit_hz=FREQS,
                output_index=indices,
                keep_index=indices,
                # C1 expects (frequency, realization, time direction).
                auto_a=csd[..., 0, 0].real.T,
                auto_b=csd[..., 1, 1].real.T,
                cross_ab=csd[..., 0, 1].T,
            )
            savemat(
                work / f"{name}_{case}.mat", {"groups": [group], "nfreq": len(FREQS)}
            )
        compute_fieldtrip(output, fieldtrip_root)
        print((data / "trgc_fieldtrip_var.json").read_text(encoding="utf-8"))
        return {
            case: _contrast(loadmat(work / f"{name}_{case}.ft.mat")["gc"]).T
            for case in csds
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh output directory."
    )
    parser.add_argument(
        "--fieldtrip-root", type=Path, help="Run the C1 Wilson comparator in MATLAB."
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True)

    csds, targets = {}, {}
    for case, a in MODELS.items():
        truth, cov, exact = _reference(a)
        targets[case] = truth
        population = np.stack([exact, exact.conj()])[:, None]
        csds[case] = np.concatenate([population, _sample_csds(a, cov)], axis=1)
    np.testing.assert_array_equal(targets["uncoupled"], 0)
    np.testing.assert_allclose(
        targets["a_to_b"], -targets["b_to_a"], atol=1e-12, rtol=0
    )
    np.testing.assert_array_less(0, targets["a_to_b"])

    scores, spectra = [], []
    wilson = _wilson(csds, args.fieldtrip_root) if args.fieldtrip_root else {}
    for case, csd in csds.items():
        estimates = {}
        for order in (1, gc_order_for_lag(TARGET_LAG_MS, FREQS)):
            predicted = _contrast(_state_space(csd, order))
            np.testing.assert_allclose(predicted[0], targets[case], atol=1e-10, rtol=0)
            estimates[f"TensorPipe p={order}"] = predicted
        if wilson:
            estimates["FieldTrip Wilson"] = wilson[case]
        for tool, curves in estimates.items():
            if not np.isfinite(curves).all():
                raise ValueError(f"{case} {tool} has missing estimates.")
            errors = np.abs(curves - targets[case])[:, SCORE]
            for seed, err, curve in zip((0, *SEEDS), errors, curves, strict=True):
                scores.append(
                    dict(
                        case=case,
                        tool=tool,
                        seed=seed,
                        mae=err.mean(),
                        max_abs=err.max(),
                    )
                )
                spectra.append(
                    pd.DataFrame(
                        dict(
                            case=case,
                            tool=tool,
                            seed=seed,
                            frequency_hz=FREQS,
                            reference=targets[case],
                            estimate=curve,
                        )
                    )
                )
            print(
                f"{case} {tool}: exact MAE {errors[0].mean():.6g}, "
                f"sample median MAE {np.median(errors[1:].mean(axis=1)):.6g}"
            )
    pd.DataFrame(scores).to_csv(args.output / "scores.csv", index=False)
    pd.concat(spectra).to_csv(args.output / "spectra.csv", index=False)


if __name__ == "__main__":
    main()
