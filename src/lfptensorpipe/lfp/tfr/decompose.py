"""Decompose a time-frequency power tensor into aperiodic and periodic components.

This file contains SpecParam-based utilities to parameterize a spectrogram/TFR
and to reconstruct (in the linear power domain):

  - the aperiodic 1/f component
  - the periodic (oscillatory peak) component
  - the full modeled spectrum

The public entry point is :func:`decompose`.
"""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Callable
from copy import copy
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..accelerator import current


def _fixed_function(freqs, offset, exponent):
    """Evaluate the fixed model directly in log10 power."""
    return offset - exponent * np.log10(freqs)


def _fixed_jacobian(freqs, offset, exponent):
    return np.column_stack((np.ones_like(freqs), -np.log10(freqs)))


def _knee_jacobian(freqs, offset, knee, exponent):
    """Columns for offset, knee and exponent in log10 power."""
    z = freqs**exponent
    inv = 1.0 / (knee + z)
    return np.column_stack(
        (np.ones_like(z), -inv / np.log(10.0), -np.log10(freqs) * z * inv)
    )


def _scaled_knee_function(freqs, offset, log_knee, exponent):
    return offset - np.log10(np.expm1(log_knee) + freqs**exponent)


def _scaled_knee_jacobian(freqs, offset, log_knee, exponent):
    jac = _knee_jacobian(freqs, offset, np.expm1(log_knee), exponent)
    jac[:, 1] *= np.exp(log_knee)
    return jac


def _fixed_floor_function(
    freqs: np.ndarray, offset: float, exponent: float, floor: float
) -> np.ndarray:
    """Power law plus a constant linear-power floor, expressed in log10 power."""
    return np.log10(10.0**offset * freqs ** (-exponent) + floor)


def _fixed_floor_jacobian(freqs, offset, exponent, floor):
    """Columns for offset, exponent and floor in median-scaled power."""
    signal = 10.0**offset * freqs ** (-exponent)
    inv = 1.0 / (signal + floor)
    return np.column_stack(
        (signal * inv, -np.log10(freqs) * signal * inv, inv / np.log(10.0))
    )


def _save_time_report(model: Any, report_path: str, page=None):
    """Save the parameter trajectories and fit quality for one epoch and channel."""
    from specparam.plts.settings import PARAM_COLORS
    from specparam.plts.templates import plot_params_over_time, plot_text
    from specparam.reports.strings import gen_settings_str, gen_time_results_str

    results = model.results.time_results
    n_windows = model.data.n_time_windows
    xlim = (-0.5, 0.5) if n_windows == 1 else (0, n_windows - 1)
    marker = "." if n_windows == 1 else None
    floor_mode = model.modes.aperiodic.name == "fixed_floor"
    single_draw = current.get() is not None
    labels = model.modes.aperiodic.params.labels
    metrics = model.results.metrics
    if floor_mode:
        summary = (
            "SpecParam: fixed_floor\n"
            "log10 P(f) = log10(10**offset * f**(-exponent) + floor) + sum(G_k)\n"
            f"Fit range: {model.data.freq_range[0]:g}-{model.data.freq_range[1]:g} Hz; "
            f"{n_windows} fitted windows\n"
            "floor: linear input-power units; exponent > 0; floor >= 0"
        )
    else:
        # Undefined metrics are printed as NaN in rc6's descriptive summary.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="All-NaN slice encountered|Mean of empty slice",
                category=RuntimeWarning,
                module=r"specparam\.utils\.array$",
            )
            summary = gen_time_results_str(model)

    # Reuse only the axes of one serial, same-length channel sequence.
    # All parameter and fit-quality values and limits are channel-specific.
    if page is not None and page[0] == n_windows:
        _, fig, title, curves = page
        title.set_text(summary)
        for axis, key in curves:
            axis.lines[0].set_ydata(results[key])
            axis.relim()
            axis.autoscale_view(scalex=False)
        fig.savefig(report_path)
        return page

    if single_draw:
        # The native writer runs off the GUI thread. Keep its PDF figure
        # independent of the application's interactive pyplot backend.
        from matplotlib.figure import Figure

        fig = Figure(figsize=(16, 20), layout="none")
    else:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(16, 20), layout="constrained")
    try:
        if floor_mode:
            if single_draw:
                axes = fig.subplots(6, 1, height_ratios=[0.6, 1, 1, 1, 1, 1.25])
                fig.subplots_adjust(
                    left=0.08, right=0.92, top=0.975, bottom=0.03, hspace=0.60
                )
            else:
                axes = fig.subplots(6, 1)
            axes[0].axis("off")
            axes[0].text(0.5, 0.5, summary, ha="center", va="center")
            parameter_axes = list(axes[1:4])
            for ax, label in zip(axes[1:4], labels):
                ax.plot(results[label], marker=".")
                ax.set(xlabel="Fitted time-window index", ylabel=label, xlim=xlim)
                ax.set_title(
                    "floor (linear input-power units)" if label == "floor" else label
                )
        else:
            if single_draw:
                axes = fig.subplots(4, 1, height_ratios=[0.95, 0.58, 0.58, 0.52])
                # The knee model adds a third scale outside the right spine.
                # Its twins must share the original subplot geometry.
                fig.subplots_adjust(
                    left=0.06,
                    right=0.84 if len(labels) > 2 else 0.94,
                    top=0.965,
                    bottom=0.04,
                    hspace=0.25,
                )
            else:
                axes = fig.subplots(4, 1, height_ratios=[1.0, 0.5, 0.5, 0.4])
            plot_text(summary, 0.5, 0.5, ax=axes[0])
            plot_params_over_time(
                None,
                [results[label] for label in labels],
                labels=labels,
                colors=[PARAM_COLORS[label] for label in labels],
                title="Aperiodic Parameters",
                add_xlabel=False,
                xlim=xlim,
                marker=marker,
                ax=axes[1],
            )
            parameter_axes = [axes[1], *fig.axes[len(axes):]]
        count = len(fig.axes)
        plot_params_over_time(
            None,
            [results[label] for label in metrics.labels],
            labels=metrics.labels if floor_mode else metrics.flabels,
            colors=[PARAM_COLORS[category] for category in metrics.categories],
            title="Fit Quality",
            xlim=xlim,
            marker=marker,
            ax=axes[-2],
        )
        plot_text(gen_settings_str(model.algorithm, False), 0.5, 0.5, ax=axes[-1])
        fig.savefig(report_path)
        if single_draw:
            metric_axes = [axes[-2], *fig.axes[count:]]
            curves = list(
                zip(
                    parameter_axes + metric_axes,
                    [*labels, *metrics.labels],
                    strict=True,
                )
            )
            return n_windows, fig, axes[0].texts[0], curves
    finally:
        if not single_draw:
            plt.close(fig)


def _make_time_model(settings):
    """Construct the rc6 time model with LFP-TensorPipe's local fit corrections."""
    from scipy.linalg import lstsq
    from scipy.optimize import OptimizeWarning, curve_fit
    from specparam import SpectralTimeModel
    from specparam.algorithms.spectral_fit import SpectralFitAlgorithm
    from specparam.data.data import Data2DT
    from specparam.data.periodic import sort_peaks
    from specparam.measures.params import compute_gauss_std
    from specparam.metrics.gof import compute_r_squared
    from specparam.modes.definitions import ap_fixed, ap_knee
    from specparam.modutils.errors import FitError

    class TimeData(Data2DT):
        @property
        def has_data(self):
            return self.power_spectra is not None and self.power_spectra.size > 0

    class FitAlgorithm(SpectralFitAlgorithm):
        def _get_pe_bounds(self, guess):
            # The joint fit uses the original search intervals, in seed order.
            self._peak_bounds = super()._get_pe_bounds(guess)
            return self._peak_bounds

        def _fit(self):
            super()._fit()
            params = self.results.params
            peaks = params.periodic.get_params("fit")
            if not peaks.size:
                return
            background = params.aperiodic.get_params("fit")
            hz, data = self.data.freqs, self.data.power_spectrum
            ap, periodic = self.modes.aperiodic, self.modes.periodic
            count = background.size
            p = np.concatenate((background, peaks.ravel()))
            bounds = np.column_stack((self._settings.ap_bounds, self._peak_bounds))
            additive = {"knee": 1, "fixed_floor": 2}.get(aperiodic_mode)
            curves = self.results.model
            residual = data - curves._ap_fit - curves._peak_fit
            for _ in range(2 if p.size <= hz.size else 0):
                columns = ap.jacobian(hz, *p[:count])
                if additive is not None:
                    # A log-coordinate step preserves a nonnegative knee or floor.
                    columns[:, additive] *= np.log(10.0) * p[additive]
                matrix = np.column_stack((columns, periodic.jacobian(hz, *p[count:])))
                step, _, rank, _ = lstsq(
                    matrix,
                    residual,
                    cond=np.sqrt(np.finfo(float).eps),
                    lapack_driver="gelsy",
                    check_finite=False,
                )
                if rank < p.size:
                    break
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    trial = p + step
                    if additive is not None:
                        trial[additive] = p[additive] * 10.0 ** step[additive]
                    trial = np.clip(trial, *bounds)
                    candidate = data - ap.func(hz, *trial[:count])
                    candidate -= periodic.func(hz, *trial[count:])
                if not candidate @ candidate < residual @ residual:
                    break
                p, residual = trial, candidate

            peaks = sort_peaks(p[count:].reshape(-1, 3), "CF")
            params.periodic.add_params("fit", peaks)
            params.aperiodic.add_params("fit", p[:count])
            curves._ap_fit = ap.func(hz, *p[:count])
            curves._peak_fit = periodic.func(hz, *peaks.ravel())
            curves._spectrum_flat = data - curves._ap_fit
            curves._spectrum_peak_rm = data - curves._peak_fit
            curves.modeled_spectrum = curves._ap_fit + curves._peak_fit

        def _fit_peaks(self, flatspec):
            residual = flatspec.copy()
            limits = np.asarray(self.settings.peak_width_limits) / 2.0
            guesses = []
            while len(guesses) < self.settings.max_n_peaks:
                peak = np.argmax(residual)
                height = residual[peak]
                if not (
                    height > self.settings.min_peak_height
                    and height > self.settings.peak_threshold * residual.std()
                ):
                    break
                # rc6 estimates FWHM from the shorter flank. Either endpoint counts.
                crossings = np.flatnonzero(residual <= height / 2.0)
                if crossings.size:
                    half_width = np.min(np.abs(crossings - peak)) * self.data.freq_res
                    sigma = np.clip(compute_gauss_std(2 * half_width), *limits)
                else:
                    sigma = limits.mean()
                guess = (self.data.freqs[peak], height, sigma)
                guesses.append(guess)
                residual -= self.modes.periodic.func(self.data.freqs, *guess)

            candidates = np.asarray(guesses).reshape(-1, 3)
            candidates = self._drop_peak_overlap(self._drop_peak_cf(candidates))
            if candidates.size > flatspec.size:
                raise FitError(
                    "Joint peak fit has more parameters than frequency bins."
                )
            if len(candidates):
                return self._fit_peak_guess(flatspec, candidates)
            return np.empty((0, 3))

        def _simple_ap_fit(self, freqs, power_spectrum):
            return self._fit_ap(freqs, power_spectrum)

        def _robust_ap_fit(self, freqs, power_spectrum):
            initial = self._simple_ap_fit(freqs, power_spectrum)
            baseline = self.modes.aperiodic.func(freqs, *initial)
            residual = np.maximum(power_spectrum - baseline, 0.0)
            cutoff = np.percentile(residual, self._settings.ap_percentile_thresh)
            selected = residual <= cutoff
            if np.count_nonzero(selected) < initial.size:
                # Include all ties at the last bin needed for the refit.
                last = initial.size - 1
                selected = residual <= np.partition(residual, last)[last]
            return self._fit_ap(freqs[selected], power_spectrum[selected], initial)

        def _fit_ap(self, freqs, power_spectrum, guess=None):
            if aperiodic_mode == "fixed":
                # Center the log coordinates before solving for the negative slope.
                x = np.log10(freqs)
                y = power_spectrum - power_spectrum[0]
                xm, ym = x.mean(), y.mean()
                dx = x - xm
                variance = dx @ dx
                if variance == 0:
                    raise FitError("Fixed background requires distinct frequencies.")
                exponent = -(dx @ (y - ym)) / variance
                return np.array([power_spectrum[0] + ym + exponent * xm, exponent])

            if guess is None:
                guess = np.clip(
                    self._get_ap_guess(freqs, power_spectrum), *self._settings.ap_bounds
                )
            func = self.modes.aperiodic.func
            jac = self.modes.aperiodic.jacobian
            if aperiodic_mode == "knee":
                # Optimize log1p(k) so the knee column stays resolved at large k.
                guess = np.array([guess[0], np.log1p(guess[1]), guess[2]])
                func, jac = _scaled_knee_function, _scaled_knee_jacobian
            try:
                with (
                    warnings.catch_warnings(),
                    np.errstate(over="ignore", invalid="ignore", divide="ignore"),
                ):
                    warnings.simplefilter("ignore", OptimizeWarning)
                    params, _ = curve_fit(
                        func,
                        freqs,
                        power_spectrum,
                        p0=guess,
                        jac=jac,
                        bounds=self._settings.ap_bounds,
                        check_finite=False,
                        maxfev=self._cf_settings.maxfev,
                        ftol=self._cf_settings.tol,
                        xtol=self._cf_settings.tol,
                        gtol=self._cf_settings.tol,
                    )
            except (ValueError, RuntimeError) as exc:
                raise FitError("Aperiodic optimizer failed for this spectrum.") from exc
            if aperiodic_mode == "knee":
                params[1] = np.expm1(params[1])
            return params

    def squared_correlation(observed, modeled):
        if np.ptp(observed) == 0 or np.ptp(modeled) == 0:
            return np.nan
        return compute_r_squared(observed, modeled)

    aperiodic_mode = settings.get("aperiodic_mode", "fixed")
    model_kwargs: Dict[str, Any] = {"aperiodic_mode": aperiodic_mode}
    # Keep the installed package's shared mode definitions untouched.
    if aperiodic_mode == "fixed":
        model_kwargs["aperiodic_mode"] = copy(ap_fixed)
        model_kwargs["aperiodic_mode"].func = _fixed_function
        model_kwargs["aperiodic_mode"].jacobian = _fixed_jacobian
    elif aperiodic_mode == "fixed_floor":
        from specparam.modes.mode import Mode

        model_kwargs["aperiodic_mode"] = Mode(
            name="fixed_floor",
            component="aperiodic",
            description="Power law plus a non-negative constant linear-power floor.",
            func=_fixed_floor_function,
            jacobian=_fixed_floor_jacobian,
            params={
                "offset": "Log10 amplitude of the power-law component.",
                "exponent": "Positive exponent of the power-law component.",
                "floor": "Non-negative constant floor in linear input-power units.",
            },
            ndim=1,
            freq_space="linear",
            powers_space="log10",
        )
        model_kwargs["ap_bounds"] = (
            (-np.inf, np.finfo(float).eps, 0.0),
            (np.inf, np.inf, np.inf),
        )
    elif aperiodic_mode == "knee":
        model_kwargs["aperiodic_mode"] = copy(ap_knee)
        model_kwargs["aperiodic_mode"].jacobian = _knee_jacobian
        model_kwargs["ap_bounds"] = ((-np.inf, 0.0, -np.inf), (np.inf,) * 3)

    model = SpectralTimeModel(
        algorithm=FitAlgorithm,
        ap_percentile_thresh=2.5,
        peak_width_limits=settings.get("peak_width_limits", [2, 12]),
        max_n_peaks=settings.get("max_n_peaks", np.inf),
        min_peak_height=settings.get("min_peak_height", 0),
        peak_threshold=settings.get("peak_threshold", 2.0),
        verbose=settings.get("verbose", False),
        **model_kwargs,
    )
    model.data = TimeData()
    model.algorithm._reset_subobjects(data=model.data)
    model.results.metrics["gof_rsquared"].func = squared_correlation
    return model


def _fit_one_epoch_channel(
    e_idx: int,
    ch_idx: int,
    psd_ft: np.ndarray,  # (n_freqs, n_times)
    freqs: np.ndarray,
    settings: Dict[str, Any],
    *,
    report_dir: Optional[str | Path] = None,
    save_prefix: Optional[str] = None,
    original_time_indices: np.ndarray | None = None,
    original_times_s: np.ndarray | None = None,
    submit_report: Callable[[Callable[..., Any]], None] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Fit each time window and evaluate its components on the supplied frequencies."""
    aperiodic_mode = settings.get("aperiodic_mode", "fixed")
    execution = current.get()
    model = _make_time_model(settings)

    n_freqs, n_times = psd_ft.shape
    if freqs.shape[0] != n_freqs:
        raise ValueError("`freqs` length must match n_freqs of psd_ft.")

    freq_range = settings.get("freq_range", None)
    components = None
    use_batch = (
        execution is not None
        and aperiodic_mode in ("fixed", "knee", "fixed_floor")
        and (
            settings["max_n_peaks"] == np.inf
            or float(settings["max_n_peaks"]).is_integer()
        )
    )
    if use_batch and aperiodic_mode == "fixed":
        from ..accelerator.spectra import fit_batch

        components = fit_batch(
            execution,
            model,
            freq_range,
            freqs,
            psd_ft,
            jobs=execution.threads - int(submit_report is not None),
        )
    elif aperiodic_mode in ("knee", "fixed_floor"):
        # Center the bounded fit so that a change of power units does not
        # change its trust region or the bins selected for the robust fit.
        model.add_data(freqs, psd_ft, freq_range=freq_range)
        log_scales = np.median(model.data.power_spectra, axis=1)
        model.data.power_spectra -= log_scales[:, None]
        if use_batch:
            from ..accelerator.spectra import fit_prepared

            _, periodic_log = fit_prepared(
                execution,
                model,
                jobs=execution.threads - int(submit_report is not None),
            )
        else:
            model.fit(convert_results=False)
        restored_results = []
        for result, log_scale in zip(model.results.group_results, log_scales):
            ap_params = np.asarray(result.aperiodic_fit, dtype=float).copy()
            ap_params[0] += log_scale
            if aperiodic_mode == "fixed_floor":
                ap_params[2] *= 10.0**log_scale
            restored_results.append(result._replace(aperiodic_fit=ap_params))
        model.results.add_results(restored_results)
        model.data.power_spectra += log_scales[:, None]
        model.results.convert_results()
        if use_batch and np.array_equal(model.data.freqs, freqs):
            # Restoring the input scale changes only the background.
            params = np.asarray([r.aperiodic_fit for r in restored_results])
            background_log = model.modes.aperiodic.func(freqs, *params.T[:, :, None])
            components = (10.0**background_log).T, (10.0**periodic_log).T
    else:
        model.fit(freqs, psd_ft, freq_range=freq_range)

    if report_dir is not None:
        os.makedirs(report_dir, exist_ok=True)
        report_path = os.path.join(
            report_dir, f"{save_prefix or 'fit'}_e{e_idx:03d}_ch{ch_idx:03d}.pdf"
        )
        plot = _save_time_report

        def render(page=None):
            try:
                if page is None:
                    return plot(model, report_path)
                return plot(model, report_path, page)
            except Exception as exc:
                raise RuntimeError(
                    f"SpecParam report export failed for epoch {e_idx}, channel {ch_idx}: {report_path}"
                ) from exc

        if submit_report is None:
            render()
        else:
            submit_report(render)
        if original_time_indices is not None:
            original_idx = np.asarray(original_time_indices, dtype=int).ravel()
            if original_idx.size != n_times:
                raise ValueError(
                    "SpecParam report time-index mapping must match fitted columns."
                )
            if original_times_s is None:
                original_seconds = original_idx.astype(float)
            else:
                all_times = np.asarray(original_times_s, dtype=float).ravel()
                original_seconds = all_times[original_idx]
            sidecar_path = Path(report_path).with_suffix(".time-index.json")
            with sidecar_path.open("w", encoding="utf-8") as stream:
                json.dump(
                    [
                        {
                            "compressed_time_index": int(compressed_idx),
                            "original_time_index": int(source_idx),
                            "original_time_seconds": float(
                                original_seconds[compressed_idx]
                            ),
                        }
                        for compressed_idx, source_idx in enumerate(original_idx)
                    ],
                    stream,
                    indent=2,
                )
                stream.write("\n")

    # The specparam distribution uses the 2.x results API: SpectralTimeModel
    # exposes one FitResults object per window through results.group_results.
    fit_results = model.results.group_results
    if len(fit_results) != n_times:
        raise RuntimeError(
            "SpecParam fit-result count does not match the spectrogram time axis."
        )

    if components is not None:
        ap_linear, per_linear = components
    else:
        ap_linear = np.empty((n_freqs, n_times), dtype=float)
        per_linear = np.empty_like(ap_linear)
        for t, result in enumerate(fit_results):
            ap_linear[:, t] = 10.0 ** model.modes.aperiodic.func(
                freqs, *result.aperiodic_fit
            )
            # The fitted Gaussian uses sigma. Empty peaks give a linear ratio of one.
            per_linear[:, t] = 10.0 ** model.modes.periodic.func(
                freqs, *result.peak_fit.ravel()
            )

    params = model.to_df().reset_index().rename(columns={"index": "time_idx"})
    params["epoch"] = int(e_idx)
    params["channel"] = int(ch_idx)

    return ap_linear, per_linear, ap_linear * per_linear, params


def decompose(
    tfr: np.ndarray,  # (n_epochs, n_channels, n_freqs, n_times)
    freqs: np.ndarray,
    *,
    times: np.ndarray | None = None,
    ch_names: list[str] | None = None,
    freq_range: Optional[Tuple[float, float]] = None,
    aperiodic_mode: str = "fixed",
    peak_width_limits: Tuple[float, float] = (2.0, 12.0),
    max_n_peaks: int | float = np.inf,
    min_peak_height: float = 0.0,
    peak_threshold: float = 2.0,
    n_jobs: int = 1,
    report_dir: Optional[str | Path] = None,
    save_prefix: str = "specparam",
    verbose: bool = False,
    valid_time_mask: np.ndarray | None = None,
    on_fit_batch: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Decompose a TFR tensor using SpecParam and return components + aperiodic params tensor.

    Parameters
    ----------
    tfr
        Power tensor with shape (n_epochs, n_channels, n_freqs, n_times).
        Values should be non-negative power (linear domain is fine; SpecParam works in log10 internally).
    freqs
        Complete, evenly spaced and increasing frequency axis in Hz, shape
        (n_freqs,). The reconstruction also uses bins outside the fitting range.
    times
        Optional time axis in seconds for metadata. If provided, must have length n_times.
    ch_names
        Optional channel-name list for metadata. If provided, must have length n_channels.
    freq_range
        Optional (fmin, fmax) used to restrict SpecParam fitting. The fit needs
        at least one positive frequency bin per aperiodic parameter.
    aperiodic_mode
        "fixed" -> [offset, exponent]; "knee" -> [offset, knee, exponent] with knee >= 0.
        "fixed_floor" -> [offset, exponent, floor], with exponent > 0 and
        floor >= 0 in linear input-power units, fitted separately per spectrum.
    peak_width_limits, max_n_peaks, min_peak_height, peak_threshold
        SpecParam peak detection settings.
    n_jobs
        Parallel jobs across (epoch, channel).
    report_dir
        Optional directory for SpecParam PDF reports (one per epoch×channel).
    save_prefix
        Prefix for saved reports.
    verbose
        Verbosity passed to SpecParam.
    on_fit_batch
        Optional observer of completed spectrum counts per epoch-channel batch.
    valid_time_mask
        Optional boolean mask selecting time columns to fit. It may have shape
        ``(n_times,)`` for a shared mask or ``(n_channels, n_times)`` for a
        channel-specific mask. Outputs retain the original time axis and skipped
        columns remain NaN.

    Returns
    -------
    tfr_aperiodic
        Linear-domain aperiodic component, shape (n_epochs, n_channels, n_freqs, n_times).
    tfr_periodic
        Linear-domain periodic (peaks) component, shape (n_epochs, n_channels, n_freqs, n_times).
    tfr_full
        Linear-domain full modeled spectrum, shape (n_epochs, n_channels, n_freqs, n_times).
    params_tensor
        Aperiodic + fit statistics tensor, shape (n_epochs, n_channels, n_params, n_times).
        The parameter names are stored in ``params_meta['axes']['freq']`` (list[str]).
    params_meta
        Metadata dict with axes + parameters used for the decomposition.

    Notes
    -----
    - The params tensor is designed to be time-aligned with the input TFR, so it can be
      masked/warped with the same utilities as other tensors.
    - ``params_meta['axes']['freq']`` intentionally stores **strings** (parameter names).
      Downstream code must not assume it is numeric.
    """
    if tfr.ndim != 4:
        raise ValueError("tfr must be 4D: (n_epochs, n_channels, n_freqs, n_times).")

    n_epochs, n_channels, n_freqs, n_times = tfr.shape
    freqs = np.asarray(freqs, dtype=float)
    if freqs.ndim != 1 or freqs.shape[0] != n_freqs:
        raise ValueError("`freqs` must be 1D and match the TFR frequency axis length.")
    steps = np.diff(freqs)
    if (
        steps.size == 0
        or not np.all(np.isfinite(freqs))
        or not np.all(steps > 0)
        or not np.allclose(steps, steps[0])
    ):
        raise ValueError(
            "The full frequency axis must be finite, increasing and evenly spaced."
        )
    low, high = freq_range if freq_range is not None else (freqs[0], freqs[-1])
    fit_bins = np.count_nonzero((freqs > 0) & (freqs >= low) & (freqs <= high))
    required_bins = 3 if aperiodic_mode in ("knee", "fixed_floor") else 2
    if fit_bins < required_bins:
        raise ValueError(
            f"SpecParam {aperiodic_mode} fitting requires at least {required_bins} "
            f"positive frequency bins in the fit range (selected {fit_bins})."
        )

    if times is not None:
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or times.shape[0] != n_times:
            raise ValueError("`times` must be 1D with length equal to tfr.shape[-1].")

    if ch_names is not None:
        if len(ch_names) != n_channels:
            raise ValueError(
                "`ch_names` length must match the TFR channel axis length."
            )

    if valid_time_mask is None:
        valid_mask_by_channel = np.ones((n_channels, n_times), dtype=bool)
    else:
        valid_mask = np.asarray(valid_time_mask, dtype=bool)
        if valid_mask.ndim == 1 and valid_mask.size == n_times:
            valid_mask_by_channel = np.broadcast_to(
                valid_mask[None, :], (n_channels, n_times)
            ).copy()
        elif valid_mask.shape == (n_channels, n_times):
            valid_mask_by_channel = valid_mask.copy()
        else:
            raise ValueError(
                "`valid_time_mask` must have shape (n_times,) or "
                "(n_channels, n_times)."
            )
    fitted_time_indices_by_channel = [
        np.flatnonzero(valid_mask_by_channel[channel_index])
        for channel_index in range(n_channels)
    ]
    time_axis = (
        np.arange(n_times, dtype=float)
        if times is None
        else np.asarray(times, dtype=float)
    )

    # Skipped columns remain NaN by construction.
    tfr_aperiodic = np.full_like(tfr, np.nan, dtype=float)
    tfr_periodic = np.full_like(tfr, np.nan, dtype=float)
    tfr_full = np.full_like(tfr, np.nan, dtype=float)

    settings: Dict[str, Any] = dict(
        peak_width_limits=peak_width_limits,
        max_n_peaks=max_n_peaks,
        min_peak_height=min_peak_height,
        peak_threshold=peak_threshold,
        aperiodic_mode=aperiodic_mode,
        verbose=verbose,
        freq_range=freq_range,
    )

    # Prepare tasks across (epoch, channel). Column compression occurs in _job.
    tasks: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for e in range(n_epochs):
        for c in range(n_channels):
            fitted_time_indices = fitted_time_indices_by_channel[c]
            if fitted_time_indices.size == 0:
                continue
            psd_ft = np.ascontiguousarray(
                tfr[e, c, :, :], dtype=float
            )  # (n_freqs, n_times)
            tasks.append((e, c, psd_ft, fitted_time_indices))

    total_fits = sum(indices.size for _, _, _, indices in tasks) if on_fit_batch else 0

    def _job(
        e: int,
        c: int,
        psd_ft: np.ndarray,
        fitted_time_indices: np.ndarray,
        submit=None,
    ):
        psd_fit = np.ascontiguousarray(psd_ft[:, fitted_time_indices], dtype=float)
        ap, per, full, df = _fit_one_epoch_channel(
            e,
            c,
            psd_fit,
            freqs,
            settings,
            report_dir=report_dir,
            save_prefix=save_prefix,
            original_time_indices=fitted_time_indices,
            original_times_s=time_axis,
            **({"submit_report": submit} if submit is not None else {}),
        )
        if on_fit_batch is not None:
            on_fit_batch(fitted_time_indices.size, total_fits)
        return e, c, fitted_time_indices, ap, per, full, df

    # Infer parameter columns from the first result.
    def _infer_param_names(df: pd.DataFrame) -> list[str]:
        exclude = {"time_idx", "epoch", "channel"}
        names: list[str] = []
        for col in df.columns:
            if col in exclude:
                continue
            # We only keep numeric columns; non-numeric entries are ignored.
            try:
                if pd.api.types.is_numeric_dtype(df[col]):
                    names.append(str(col))
            except Exception:
                continue
        if not names:
            raise RuntimeError(
                "SpecParam returned no numeric parameter columns (unexpected). "
                "Check SpecParam version and model.to_df() output."
            )
        return names

    schema_reference_fit = False
    schema_reference_time_index: int | None = None
    if tasks:
        execution = current.get()
        if (
            execution is not None
            and execution.threads > 1
            and report_dir is not None
            and aperiodic_mode in ("fixed", "knee", "fixed_floor")
        ):
            from concurrent.futures import ThreadPoolExecutor
            from contextvars import copy_context

            # A single writer owns the figure. Allow one waiting channel so
            # the first PDF does not block independent fitting on the CPU.
            previous = pending = None
            with ThreadPoolExecutor(max_workers=1) as renderer:

                def draw_after(prior, draw):
                    page = prior.result() if prior is not None else None
                    execution.check_cancel()
                    return draw(page)

                def submit(draw):
                    nonlocal previous, pending
                    if previous is not None:
                        previous.result()
                    execution.check_cancel()
                    previous, pending = pending, renderer.submit(
                        copy_context().run, draw_after, pending, draw
                    )

                results = [_job(*task, submit=submit) for task in tasks]
                if pending is not None:
                    pending.result()
        else:
            results = Parallel(n_jobs=int(n_jobs), backend="loky")(
                delayed(_job)(e, c, psd, fitted_indices)
                for e, c, psd, fitted_indices in tasks
            )
        if len(results) == 0:
            raise RuntimeError(
                "No results returned from SpecParam decomposition (unexpected)."
            )
        param_names = _infer_param_names(results[0][6])
    else:
        if n_epochs < 1 or n_channels < 1 or n_times < 1:
            raise RuntimeError(
                "SpecParam schema-reference fit requires a non-empty input tensor."
            )
        reference = np.ascontiguousarray(tfr[0, 0, :, 0:1], dtype=float)
        results = []
        if np.all(np.isfinite(reference) & (reference > 0)):
            from specparam.modutils.errors import FitError, NoModelError

            try:
                _, _, _, reference_df = _fit_one_epoch_channel(
                    0,
                    0,
                    reference,
                    freqs,
                    settings,
                    report_dir=None,
                    save_prefix=save_prefix,
                )
            except (FitError, NoModelError):
                pass
            else:
                param_names = _infer_param_names(reference_df)
                schema_reference_fit = True
                schema_reference_time_index = 0
        if not schema_reference_fit:
            model = _make_time_model(settings)
            # These are the fields exported by model.to_df() without peak bands.
            param_names = [
                *model.modes.aperiodic.params.indices,
                *model.results.metrics.labels,
            ]

    n_params = len(param_names)
    params_tensor = np.full(
        (n_epochs, n_channels, n_params, n_times), np.nan, dtype=np.float64
    )

    # Collect outputs.
    for e, c, fitted_time_indices, ap, per, full, df in results:
        tfr_aperiodic[e, c][:, fitted_time_indices] = ap
        tfr_periodic[e, c][:, fitted_time_indices] = per
        tfr_full[e, c][:, fitted_time_indices] = full

        if not isinstance(df, pd.DataFrame) or "time_idx" not in df.columns:
            raise RuntimeError(
                "SpecParam output DataFrame is missing required 'time_idx' column."
            )

        # Validate param columns exist.
        missing = [p for p in param_names if p not in df.columns]
        if missing:
            raise RuntimeError(
                "SpecParam parameter columns mismatch across channels/epochs. "
                f"Missing columns: {missing}"
            )

        compressed_time_idx = df["time_idx"].astype(int).to_numpy()
        if compressed_time_idx.size == 0:
            continue
        if np.any(compressed_time_idx < 0) or np.any(
            compressed_time_idx >= fitted_time_indices.size
        ):
            raise RuntimeError(
                "SpecParam returned time_idx outside the compressed time axis."
            )
        original_time_idx = fitted_time_indices[compressed_time_idx]
        df = df.copy()
        df["time_idx"] = original_time_idx

        vals = df[param_names].to_numpy(dtype=float)  # (n_rows, n_params)
        if vals.shape[0] != original_time_idx.shape[0]:
            raise RuntimeError("SpecParam params rows do not match time_idx length.")

        # NOTE:
        # NumPy's advanced indexing reorders axes when integer indices appear before
        # an index array (time_idx). Assign via a 2D view so the intended layout is
        # explicit: (param, time).
        params_tensor[e, c][:, original_time_idx] = vals.T.astype(
            np.float64, copy=False
        )

    # --- metadata ---
    if ch_names is None:
        ch_axis = [str(i) for i in range(n_channels)]
    else:
        ch_axis = [str(c) for c in ch_names]

    uniform_fitted_indices = (
        bool(
            all(
                np.array_equal(
                    fitted_time_indices_by_channel[0],
                    fitted_time_indices_by_channel[channel_index],
                )
                for channel_index in range(1, n_channels)
            )
        )
        if n_channels > 0
        else True
    )
    fitted_time_indices_shared = (
        [int(item) for item in fitted_time_indices_by_channel[0].tolist()]
        if n_channels > 0 and uniform_fitted_indices
        else None
    )

    params_meta: Dict[str, Any] = dict(
        axes=dict(
            epoch=np.arange(n_epochs, dtype=int),
            channel=np.array(ch_axis, dtype=object),
            # IMPORTANT: param names are strings (not numeric frequencies).
            freq=list(param_names),
            time=np.asarray(time_axis, dtype=float),
            shape=tuple(params_tensor.shape),
        ),
        params=dict(
            source="specparam.SpectralTimeModel",
            freq_range=(
                tuple(map(float, freq_range)) if freq_range is not None else None
            ),
            aperiodic_mode=str(aperiodic_mode),
            peak_width_limits=tuple(map(float, peak_width_limits)),
            max_n_peaks=float(max_n_peaks) if max_n_peaks is not None else None,
            min_peak_height=float(min_peak_height),
            peak_threshold=float(peak_threshold),
            n_jobs=int(n_jobs),
            fitted_time_indices=fitted_time_indices_shared,
            fitted_time_indices_by_channel=[
                [int(item) for item in indices.tolist()]
                for indices in fitted_time_indices_by_channel
            ],
            schema_reference_fit=bool(schema_reference_fit),
            schema_reference_time_index=schema_reference_time_index,
        ),
    )

    return tfr_aperiodic, tfr_periodic, tfr_full, params_tensor, params_meta


def make_gof_rsquared_masker(params_tensor_4d, params_meta, threshold):

    params = np.asarray(params_tensor_4d)
    if params.ndim != 4:
        raise ValueError(
            "params_tensor_4d must be 4D: (n_epochs, n_channels, n_params, n_times). "
            f"Got shape={params.shape}."
        )

    param_names = list(
        params_meta["axes"]["freq"]
    )  # KeyError if missing (as requested)
    qc_idx = param_names.index("gof_rsquared")  # ValueError if missing (as requested)

    qc = params[:, :, qc_idx, :]  # (n_epochs, n_channels, n_times)
    mask_bad = (qc < threshold) | (~np.isfinite(qc))  # NaN/inf are bad

    n_epochs, n_channels, _, n_times = params.shape

    def masker(tensor_4d):
        x = np.asarray(tensor_4d)
        if x.ndim != 4:
            raise ValueError(f"Input tensor must be 4D. Got shape={x.shape}.")
        if (
            (x.shape[0] != n_epochs)
            or (x.shape[1] != n_channels)
            or (x.shape[3] != n_times)
        ):
            raise ValueError(
                "Input tensor must match (n_epochs, n_channels, n_times) of params_tensor_4d. "
                f"Expected first dims ({n_epochs}, {n_channels}) and last dim {n_times}, got {x.shape}."
            )

        out = (
            x.astype(np.float64, copy=True)
            if not np.issubdtype(x.dtype, np.floating)
            else x.copy()
        )
        out[np.broadcast_to(mask_bad[:, :, None, :], out.shape)] = np.nan
        return out

    return masker
