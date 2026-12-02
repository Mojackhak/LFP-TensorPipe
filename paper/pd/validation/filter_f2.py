"""Paired ground-truth accuracy and line-noise diagnostics on whole F2 records."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from time import perf_counter
import json
import scipy

import mne
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from mne.time_frequency.multitaper import _compute_mt_params, _mt_spectra, _psd_from_mt

from lfptensorpipe.preproc.filter import finalize_reviewed_lfp_filter
from lfptensorpipe.preproc.notch import default_notch_model, effective_notch_model
from .filter_io import raw_for, input_data, external_data, input_manifest, write_manifest
from .sync_config import atomic_write_csv, atomic_write_pickle, trash_existing_paths

MODELS = ("sinusoidal_regression", "mne_spectrum_fit", "cleanline", "removepli")
EXTERNAL = ("ft_bs", "ft_dft_zero", "ft_dft_neighbour", "mat_cleanline")
BANDS = ((13, 20), (20, 35))


def notch_model(method, adaptive=False):
    spec = default_notch_model()
    spec.update(enabled=True, method=method)
    params = spec["params_by_method"][method]
    params["limit_over_subtraction"] = adaptive
    if method == "removepli":
        params.update(
            fundamental_frequency_hz=50.0,
            harmonic_count=3,
            frequency_initialization="matlab",
        )
    return spec


@lru_cache(maxsize=2)
def mt_parameters(n, fs):
    # Two record lengths share fixed DPSS tapers across thousands of method outputs.
    tapers, eig, _ = _compute_mt_params(n, fs, 1.0, True, False, verbose=False)
    return tapers, np.sqrt(eig)[:, None]


def spectrum(x, fs):
    x = np.atleast_2d(x)
    tapers, weights = mt_parameters(x.shape[-1], fs)
    densities = []
    for ch in x:
        transformed, _ = _mt_spectra(ch[None, :], tapers, fs)
        densities.append(_psd_from_mt(transformed, weights)[0] / fs)
    return np.asarray(densities)


def bandpower(psd, f, lo, hi):
    mask = (f >= lo) & (f <= hi)
    return np.trapezoid(psd[:, mask], x=f[mask], axis=1)


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=-1))


def apply_method(raw, method, targets):
    if method == "none":
        return raw.get_data()
    model = None
    width = 1.0
    if method.startswith("fir_"):
        width = float(method.split("_")[1])
    else:
        base, state = method.rsplit("_", 1)
        model = notch_model(base, state == "on")
    filtered, _ = finalize_reviewed_lfp_filter(
        raw,
        reviewed_annotations=raw.annotations,
        reviewed_bads=[],
        l_freq=None,
        h_freq=None,
        notches=targets,
        notch_widths=width,
        isolate_bad_boundaries=False,
        mark_filter_edges=False,
        notch_model=model,
        n_jobs=1,
    )
    return filtered.get_data()


def score_f2_case(case, cfg, part, settings=None):
    root = cfg.root
    dest = root / "replicates" / (case["case_id"] + "_" + part + ".pkl")
    key = case["input_key"]
    settings = part_settings(cfg, part) if settings is None else settings
    retained = set()
    rows, timings, traces = [], [], {}
    if dest.exists():
        existing = pd.read_pickle(dest)
        if existing["input_key"] == key:
            retained = {m for m, s in settings.items() if existing["settings"].get(m) == s}
            if retained == set(settings):
                return dest
            rows = [r for r in existing["rows"] if r["method"] in retained]
            timings = [r for r in existing["timing"] if r["method"] in retained]
            traces = {m: d for m, d in existing["traces"].items() if m in retained}
    data = input_data(root, case)
    s, x, i = data["s"], data["x"], data["i"]
    fs = cfg.base.sfreq
    f = np.fft.rfftfreq(s.shape[-1], 1 / fs)
    ps = spectrum(s, fs)
    no_line = not np.any(i)
    pi = np.zeros_like(ps) if no_line else spectrum(i, fs)
    targets = cfg.f2["targets_hz"]
    line_powers = {h: bandpower(pi, f, h - 1.5, h + 1.5) for h in targets}
    betas = [bandpower(ps, f, *band) for band in BANDS]
    raw = raw_for(x, fs)
    external = external_data(root, case) if part == "external" else {}
    methods = [m for m in settings if m not in retained]
    summary = {k: case[k] for k in ("case_id", "duration", "scenario", "replicate")}
    for method in methods:
        start = perf_counter()
        if part == "external":
            y = np.atleast_2d(external[method])
            seconds = float(external["timing"][method])
        else:
            y = apply_method(raw, method, targets)
            seconds = perf_counter() - start
        if y.shape != s.shape or not np.all(np.isfinite(y)):
            raise ValueError(f"Invalid {method} waveform for {case['case_id']}")
        timings.append({**summary, "method": method, "seconds": seconds})
        err = y - s
        wave_error = rms(err)
        nrmse = wave_error / rms(s)
        yc = y - y.mean(axis=1, keepdims=True)
        sc = s - s.mean(axis=1, keepdims=True)
        corr = np.sum(yc * sc, axis=1) / np.sqrt(np.sum(yc * yc, axis=1) * np.sum(sc * sc, axis=1))
        py = ps if method == "none" and no_line else spectrum(y, fs)
        pe = None if no_line else (pi if method == "none" else spectrum(err, fs))
        delta = 10 * np.log10(py / ps)
        beta = [10 * np.log10(bandpower(py, f, *band) / ref) for band, ref in zip(BANDS, betas)]
        for h in targets:
            core = np.abs(f - h) <= 1.5
            offset = np.abs(f - h)
            side = (offset > 1.5) & (offset <= 5)
            depth = np.maximum(0, -np.min(delta[:, core], axis=1))
            peak = np.maximum(0, np.max(delta[:, core], axis=1))
            adjacent = np.mean(np.abs(delta[:, side]), axis=1)
            if no_line:
                atten = np.full(s.shape[0], np.nan)
            else:
                with np.errstate(divide="ignore"):
                    atten = 10 * np.log10(line_powers[h] / bandpower(pe, f, h - 1.5, h + 1.5))
            for ch in range(s.shape[0]):
                rows.append(
                    {
                        **summary,
                        "method": method,
                        "channel": raw.ch_names[ch],
                        "target_hz": h,
                        "subtraction_rmse_uv": wave_error[ch] * 1e6,
                        "nrmse": nrmse[ch],
                        "pearson_r": corr[ch],
                        "attenuation_db": atten[ch],
                        "over_subtraction_db": depth[ch],
                        "residual_peak_db": peak[ch],
                        "adjacent_error_db": adjacent[ch],
                        "low_beta_error_db": beta[0][ch],
                        "high_beta_error_db": beta[1][ch],
                    }
                )
        if (
            case["duration"] == 60
            and case["scenario"] == "stationary_20"
            and case["replicate"] == 0
            and part == "native"
            and method.rsplit("_", 1)[0] in MODELS
        ):
            at = s.shape[1] // 2
            sl = slice(at, at + round(0.1 * fs))
            traces[method] = dict(
                time_s=np.arange(0, sl.stop - sl.start) / fs, truth=i[0, sl], removed=(x - y)[0, sl]
            )
    result = dict(input_key=key, settings=settings, rows=rows, timing=timings, traces=traces)
    trash_existing_paths([dest])
    atomic_write_pickle(result, dest)
    return dest


def part_settings(cfg, part):
    settings = {
        "mne": mne.__version__,
        "scipy": scipy.__version__,
        "targets_hz": cfg.f2["targets_hz"],
        "mt_full_bandwidth_hz": 1.0,
        "target_halfwidth_hz": 1.5,
        "sideband_outer_hz": 5.0,
    }
    settings["beta_bands_hz"] = [list(b) for b in BANDS]
    if part == "native":
        method_specs = {"none": {}, "fir_1": {"width_hz": 1.0}, "fir_2": {"width_hz": 2.0}}
        for name in MODELS:
            for state in ("off", "on"):
                model = effective_notch_model(notch_model(name, state == "on"))
                params = model["params"]
                # Archived F2 fingerprints imply the original MATLAB initialization.
                if params.get("frequency_initialization") == "matlab":
                    params.pop("frequency_initialization")
                method_specs[f"{name}_{state}"] = params
    else:
        from scipy.io import loadmat

        first = next(c for c in input_manifest(cfg) if c["stage"] == "f2")
        path = cfg.root / "external" / (first["case_id"] + ".mat")
        versions = loadmat(path, variable_names=["software"], simplify_cells=True)["software"]
        method_specs = {
            method: {
                "revision": versions["cleanline" if method == "mat_cleanline" else "fieldtrip"],
                "matlab": versions["matlab"],
            }
            for method in EXTERNAL
        }
    return {method: {**settings, "estimator": params} for method, params in method_specs.items()}


def compute_f2_parts(cfg, part, workers, overwrite=False):
    signature = part_settings(cfg, part)
    manifest_path = cfg.root / "manifest" / f"f2_{part}_settings.json"
    if (
        manifest_path.is_file()
        and json.loads(manifest_path.read_text()) != signature
        and not overwrite
    ):
        raise ValueError(
            f"F2 {part} numerical settings changed. Select the F2 stage with --overwrite."
        )
    write_manifest(manifest_path, json.dumps(signature, indent=2) + "\n", overwrite)
    items = [c for c in input_manifest(cfg) if c["stage"] == "f2"]
    (cfg.root / "replicates").mkdir(exist_ok=True)
    worker = partial(score_f2_case, cfg=cfg, part=part, settings=signature)
    if workers == 1:
        for n, case in enumerate(items, 1):
            worker(case)
            if n % 20 == 0:
                print(f"F2 {part}: {n}/{len(items)}", flush=True)
    else:
        with ProcessPoolExecutor(workers) as pool:
            for n, _ in enumerate(pool.map(worker, items, chunksize=1), 1):
                if n % 20 == 0:
                    print(f"F2 {part}: {n}/{len(items)}", flush=True)


def paired_f2(reps, primary):
    units = reps.drop_duplicates(["case_id", "method", "channel"])
    units = units.groupby(
        ["duration", "scenario", "replicate", "method"], as_index=False
    ).subtraction_rmse_uv.mean()
    paired = []
    for model in MODELS:
        vals = units[units.method.isin([model + "_on", model + "_off"])]
        pivot = vals.pivot(
            index=["duration", "scenario", "replicate"],
            columns="method",
            values="subtraction_rmse_uv",
        ).reset_index()
        pivot["difference_uv"] = pivot[model + "_on"] - pivot[model + "_off"]
        pivot["model"] = model
        paired.append(pivot[["duration", "scenario", "replicate", "model", "difference_uv"]])
    pairs = pd.concat(paired, ignore_index=True)
    contrasts = []
    for (duration, scenario, model), gr in pairs.groupby(["duration", "scenario", "model"]):
        d = gr.difference_uv.to_numpy()
        mean = d.mean()
        se = stats.sem(d)
        critical = stats.t.ppf(0.975, len(d) - 1)
        is_primary = scenario in primary
        if not is_primary:
            p = np.nan
        elif np.all(d == 0):
            p = 1.0
        elif se == 0:
            p = float(mean >= 0)
        else:
            p = stats.t.cdf(mean / se, len(d) - 1)
        contrasts.append(
            dict(
                duration=duration,
                scenario=scenario,
                model=model,
                n=len(d),
                mean_diff_uv=mean,
                ci_low_uv=mean - critical * se,
                ci_high_uv=mean + critical * se,
                primary=is_primary,
                p_one_sided=p,
            )
        )
    result = pd.DataFrame(contrasts)
    mask = result.primary
    result["p_holm"] = np.nan
    result.loc[mask, "p_holm"] = multipletests(result.loc[mask, "p_one_sided"], method="holm")[1]
    result["on_superior"] = mask & (result.mean_diff_uv < 0) & (result.p_holm < 0.05)
    return pairs, result


def score_f2(cfg, workers, overwrite=False):
    items = [c for c in input_manifest(cfg) if c["stage"] == "f2"]
    rows, times, traces = [], [], {}
    for part in ("native", "external"):
        compute_f2_parts(cfg, part, workers, overwrite)
        for case in items:
            r = pd.read_pickle(cfg.root / "replicates" / (case["case_id"] + "_" + part + ".pkl"))
            rows.extend(r["rows"])
            times.extend(r["timing"])
            traces.update(r["traces"])
    reps = pd.DataFrame(rows)
    timing = pd.DataFrame(times)
    pairs, contrasts = paired_f2(reps, cfg.f2["primary"])
    measures = [
        "subtraction_rmse_uv",
        "nrmse",
        "pearson_r",
        "attenuation_db",
        "over_subtraction_db",
        "residual_peak_db",
        "adjacent_error_db",
        "low_beta_error_db",
        "high_beta_error_db",
    ]
    summary = reps.groupby(["duration", "scenario", "method", "target_hz"], as_index=False)[
        measures
    ].mean()
    for name, df in (
        ("line_noise_replicates", reps),
        ("line_noise", summary),
        ("runtime", timing),
        ("paired_seeds", pairs),
        ("paired_contrasts", contrasts),
    ):
        atomic_write_csv(df, cfg.root / f"filter_f2_{name}.csv")
    atomic_write_pickle(traces, cfg.root / "filter_f2_traces.pkl")
    return {"F2 methods": summary, "F2 paired contrasts": contrasts, "F2 runtimes": timing}
