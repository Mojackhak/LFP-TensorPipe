"""F4 matched MNE calls and original MATLAB translations on synthetic inputs."""

from unittest.mock import patch
import mne
import numpy as np
import pandas as pd
from lfptensorpipe.preproc import cleanline
from lfptensorpipe.preproc.notch import (
    effective_notch_model,
    model_uses_whole_segment,
    subtract_notch_model,
)
from .filter_band_boundary import run_filter, edge_mask
from .filter_f2 import MODELS, notch_model
from .filter_io import input_manifest, input_data, external_data, raw_for
from .sync_config import atomic_write_csv, atomic_write_pickle


def _matlab_candidates(grid, center, radius):
    low = np.argmin(abs(grid - (center - radius)))
    high = np.argmin(abs(grid - (center + radius)))
    return grid[low : high + 1]


def _matlab_fit(block, time, fs, h0, h0sq, grid, index, center, radius):
    frequency = grid[index]
    coef = block @ np.exp(-2j * np.pi * frequency * time) / fs
    return frequency, np.dot(coef[::2], h0) / h0sq


def direct_fir(x, fs):
    filtered = mne.filter.filter_data(
        x, fs, 1.0, 200.0, phase="zero", fir_design="firwin", verbose=False
    )
    return mne.filter.notch_filter(
        filtered,
        fs,
        [50.0, 100.0, 150.0],
        notch_widths=1.0,
        phase="zero",
        fir_design="firwin",
        verbose=False,
    )


def score_f4(cfg):
    fs = cfg.base.sfreq
    rows, traces = [], []
    targets = [50.0, 100.0, 150.0]
    for case in (c for c in input_manifest(cfg) if c["stage"] == "f4"):
        x = input_data(cfg.root, case)["x"]
        ext = external_data(cfg.root, case)
        p, n = x.shape

        def wave(check, actual, ref, tolerance, variant=""):
            actual, ref = np.atleast_2d(actual), np.atleast_2d(ref)
            if actual.shape != ref.shape:
                raise ValueError(f"{check}: mismatched waveform shapes {actual.shape}, {ref.shape}")
            delta = actual - ref
            maximum = np.max(abs(delta))
            norm = np.linalg.norm(ref)
            rows.append(
                dict(
                    check=check,
                    channels=p,
                    variant=variant,
                    max_abs_delta_v=maximum,
                    tolerance_v=tolerance,
                    relative_l2=np.linalg.norm(delta) / norm if norm else np.nan,
                    passed=bool(maximum <= tolerance),
                    samples=actual.size,
                    observed="",
                    expected="",
                )
            )
            at = actual.shape[1] // 2
            sl = slice(at, min(at + round(0.1 * fs), actual.shape[1]))
            traces.append(
                dict(
                    check=check,
                    channels=p,
                    variant=variant,
                    tolerance_v=tolerance,
                    max_abs_delta_v=maximum,
                    actual=actual[0, sl],
                    reference=ref[0, sl],
                    time_s=np.arange(sl.stop - sl.start) / fs,
                )
            )

        def contract(check, ok, observed, expected, variant=""):
            rows.append(
                dict(
                    check=check,
                    channels=p,
                    variant=variant,
                    max_abs_delta_v=np.nan,
                    tolerance_v=np.nan,
                    relative_l2=np.nan,
                    passed=bool(ok),
                    samples=np.nan,
                    observed=str(observed),
                    expected=str(expected),
                )
            )

        raw = raw_for(x, fs)
        direct = (
            raw.copy()
            .filter(1.0, 200.0, verbose=False)
            .notch_filter(targets, notch_widths=1.0, verbose=False)
        )
        continuous, _ = run_filter(x, fs, notch=True)
        wave("bp_notch_continuous", continuous.get_data(), direct.get_data(), 0)
        isolated, _ = run_filter(x, fs, notch=True, isolate=True)
        wave("isolated_no_annotations", isolated.get_data(), direct.get_data(), 0)
        hv = [continuous.info[k] for k in ("highpass", "lowpass")]
        rv = [direct.info[k] for k in ("highpass", "lowpass")]
        contract("header_passband", hv == rv, hv, rv)
        for desc, unit_scope, duration in (
            ("global", (), 0.5),
            ("channel", ("ch01",), 0.5),
            ("point", (), 0.0),
        ):
            aa = round(3 * fs)
            bb = aa + round(duration * fs)
            ann = mne.Annotations(
                [3.0], [duration], ["BAD" if duration else "EDGE"], ch_names=[unit_scope]
            )
            out, _ = run_filter(x, fs, notch=True, isolate=True, annotations=ann)
            actual = out.get_data()
            for ch in range(p):
                if not unit_scope or ch == 0:
                    for k, (a, b) in enumerate(((0, aa), (bb, n))):
                        wave(
                            "isolated_segments",
                            actual[ch, a:b],
                            direct_fir(x[ch, a:b], fs),
                            0,
                            f"{desc}/ch{ch+1:02d}/segment{k+1}",
                        )
                    if duration:
                        wave(
                            "bad_reference_values",
                            actual[ch, aa:bb],
                            direct.get_data()[ch, aa:bb],
                            0,
                            f"{desc}/ch{ch+1:02d}",
                        )
                else:
                    wave(
                        "isolated_segments",
                        actual[ch],
                        direct_fir(x[ch], fs),
                        0,
                        f"{desc}/ch{ch+1:02d}/whole",
                    )
        extended = np.tile(x, (1, 3))
        mark_annot = mne.Annotations([12.0], [0.5], ["BAD"])
        marked, rep = run_filter(
            extended, fs, notch=True, isolate=True, mark=True, annotations=mark_annot
        )
        hp = mne.filter.create_filter(None, fs, 1.0, 200.0, verbose=False)
        centers = np.asarray(targets)
        notch = mne.filter.create_filter(
            None,
            fs,
            centers + 1,
            centers - 1,
            l_trans_bandwidth=0.5,
            h_trans_bandwidth=0.5,
            verbose=False,
        )
        radius = (len(hp) - 1) // 2 + (len(notch) - 1) // 2
        expected = np.zeros(extended.shape[1], bool)
        for a, b in ((0, int(12 * fs)), (int(12.5 * fs), extended.shape[1])):
            expected[a : min(a + radius, b)] = True
            expected[max(a, b - radius) : b] = True
        matches = all(
            np.array_equal(edge_mask(marked.annotations, ch, len(expected), fs), expected)
            for ch in marked.ch_names
        )
        contract(
            "edge_radius",
            matches and rep["support_radius_samples"] == radius,
            (rep["support_radius_samples"], matches),
            (radius, True),
        )
        for method in MODELS:
            spec = notch_model(method, True)
            whole = model_uses_whole_segment(effective_notch_model(spec))
            try:
                run_filter(x, fs, band=False, notch=True, isolate=True, mark=True, model=spec)
            except ValueError as error:
                if "whole-segment" not in str(error):
                    raise
                rejected = True
            else:
                rejected = False
            contract(
                "adaptive_whole_segment_gate",
                whole and rejected,
                (whole, rejected),
                (True, True),
                method,
            )
        spec = effective_notch_model(notch_model("mne_spectrum_fit"))
        actual = subtract_notch_model(x, fs, targets, spec)
        ref = mne.filter.notch_filter(
            x,
            fs,
            targets,
            method="spectrum_fit",
            filter_length=int(4 * fs),
            notch_widths=spec["params"]["fit_width_hz"],
            mt_bandwidth=spec["params"]["multitaper_bandwidth_hz"],
            verbose=False,
        )
        wave("mne_spectrum_fit", actual, ref, 0)
        # These two substitutions reproduce the original MATLAB grid, as in the
        # established translation test. Production refinement is evaluated in F2.
        with patch.object(cleanline, "_candidate_frequencies", _matlab_candidates), patch.object(
            cleanline, "_refine_line", _matlab_fit
        ):
            actual = subtract_notch_model(
                x, fs, targets, effective_notch_model(notch_model("cleanline"))
            )
        wave("cleanline_oracle", actual, ext["mat_cleanline"], 1e-13, "upstream_bin_rounded")
        removepli_model = notch_model("removepli")
        removepli_model["params_by_method"]["removepli"]["frequency_initialization"] = "matlab"
        actual = subtract_notch_model(
            x, fs, targets, effective_notch_model(removepli_model)
        )
        wave("removepli_oracle", actual, ext["mat_removepli"], 1e-13)
    table = pd.DataFrame(rows)
    atomic_write_csv(table, cfg.root / "filter_f4_equivalence.csv")
    atomic_write_pickle(traces, cfg.root / "filter_f4_traces.pkl")
    return {"F4 equivalence": table}
