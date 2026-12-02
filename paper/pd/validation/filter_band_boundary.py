"""F1 band-pass response and F3 matched synthetic boundary comparisons."""

import numpy as np
import pandas as pd
import mne
from scipy import signal
from lfptensorpipe.preproc.filter import finalize_reviewed_lfp_filter
from .filter_io import raw_for, annotations_for, input_manifest, input_data, external_data
from .filter_f2 import MODELS, notch_model, spectrum, bandpower, BANDS, rms
from .sync_config import atomic_write_csv, atomic_write_pickle


def run_filter(
    x, fs, *, band=True, notch=False, model=None, annotations=None, isolate=False, mark=False
):
    raw = raw_for(x, fs)
    if annotations is None:
        annotations = raw.annotations
    return finalize_reviewed_lfp_filter(
        raw,
        reviewed_annotations=annotations,
        reviewed_bads=[],
        l_freq=1.0 if band else None,
        h_freq=200.0 if band else None,
        notches=[50.0, 100.0, 150.0] if notch else None,
        notch_widths=1.0,
        notch_model=model,
        isolate_bad_boundaries=isolate,
        mark_filter_edges=mark,
        n_jobs=1,
    )


def lag_samples(x, ref):
    cc = signal.correlate(x - x.mean(), ref - ref.mean(), mode="full", method="fft")
    return int(np.argmax(cc) - len(ref) + 1)


def score_f1(cfg):
    fs = cfg.base.sfreq
    n = round(fs * cfg.f1["duration_s"])
    h = mne.filter.create_filter(
        None, fs, 1.0, 200.0, phase="zero", fir_design="firwin", verbose=False
    )
    delay = (len(h) - 1) // 2
    frequencies = np.fft.rfftfreq(n, 1 / fs)
    H0 = np.fft.rfft(h, n) * np.exp(2j * np.pi * frequencies * delay / fs)
    pb = (frequencies >= 1) & (frequencies <= 200)
    # The independent FieldTrip FIR has orders 34 and 1650 at 500 Hz.
    margin = max(delay, (34 + 1650) // 2)
    center = slice(margin, n - margin)
    rows, curves = [], []
    for case in (c for c in input_manifest(cfg) if c["stage"] == "f1"):
        d = input_data(cfg.root, case)
        ext = external_data(cfg.root, case)
        clean = signal.fftconvolve(d["s"], h[None, :], mode="same", axes=-1)[:, center]
        freq_clean = np.fft.rfftfreq(clean.shape[1], 1 / fs)
        pclean = spectrum(clean, fs)
        pref = [bandpower(pclean, freq_clean, *b) for b in BANDS]
        outputs = {}
        for name in ("TensorPipe", "FieldTrip FIR", "FieldTrip Butterworth"):
            if name == "TensorPipe":
                ys = {
                    k: run_filter(np.atleast_2d(d[k]), fs)[0].get_data()
                    for k in ("x", "white", "impulse")
                }
            else:
                prefix = "firws" if name == "FieldTrip FIR" else "but"
                ys = {k: np.atleast_2d(ext[f"{prefix}_{k}"]) for k in ("x", "white", "impulse")}
            output = ys["x"][:, center]
            outputs[name] = output
            H = np.fft.rfft(np.roll(ys["impulse"][0], -n // 2))
            w = d["white"][:, center]
            ywhite = ys["white"][:, center]
            params = dict(fs=fs, window="hann", nperseg=int(8 * fs), noverlap=int(4 * fs))
            fw, cxy = signal.csd(w, ywhite, **params)
            _, px = signal.welch(w, **params)
            Hw = cxy.sum(axis=0) / px.sum(axis=0)
            if case["replicate"] == 0:
                curves.append(dict(method=name, kind="impulse", frequency=frequencies, response=H))
            curves.append(
                dict(
                    method=name,
                    kind="white",
                    replicate=case["replicate"],
                    frequency=fw,
                    response=Hw,
                )
            )
            pout = spectrum(output, fs)
            beta = [
                10 * np.log10(bandpower(pout, freq_clean, *b) / truth)
                for b, truth in zip(BANDS, pref)
            ]
            for j, (wave, ref) in enumerate(zip(output, clean)):
                rows.append(
                    dict(
                        case_id=case["case_id"],
                        replicate=case["replicate"],
                        channel=f"ch{j+1:02d}",
                        method=name,
                        lag_vs_clean_samples=lag_samples(wave, ref),
                        pearson_vs_clean=np.corrcoef(wave, ref)[0, 1],
                        nrmse_vs_clean=rms(wave - ref) / rms(ref),
                        low_beta_error_db=beta[0][j],
                        high_beta_error_db=beta[1][j],
                        max_complex_error=float(np.max(abs(H[pb] - H0[pb]))),
                        max_phase_error_deg=float(
                            np.max(abs(np.angle(H[pb] * H0[pb].conj(), deg=True)))
                        ),
                        max_gain_error_db=float(
                            np.max(abs(20 * np.log10(abs(H[pb]) / abs(H0[pb]))))
                        ),
                    )
                )
        block = rows[-3 * len(clean) :]
        for row in block:
            j = int(row["channel"][2:]) - 1
            wave = outputs[row["method"]][j]
            ref = outputs["TensorPipe"][j]
            row["lag_vs_tensorpipe_samples"] = lag_samples(wave, ref)
            row["pearson_vs_tensorpipe"] = np.corrcoef(wave, ref)[0, 1]
            row["nrmse_vs_tensorpipe"] = rms(wave - ref) / rms(ref)
    curves.append(dict(method="Centered theory", kind="theory", frequency=frequencies, response=H0))
    table = pd.DataFrame(rows)
    atomic_write_csv(table, cfg.root / "filter_f1_bandpass.csv")
    atomic_write_pickle(curves, cfg.root / "filter_f1_response.pkl")
    return {"F1 bandpass": table}


def edge_mask(annotations, ch, n, fs):
    mask = np.zeros(n, dtype=bool)
    for onset, dur, desc, scope in zip(
        annotations.onset, annotations.duration, annotations.description, annotations.ch_names
    ):
        if desc == "EDGE_filter" and (not scope or ch in scope):
            start = round(onset * fs)
            mask[start : round((onset + dur) * fs)] = True
    return mask


def f3_measurements(delta, meta, picks, fs, trace_len, settings, edges=None):
    n = delta.shape[1]
    a = round(settings["bad_start_s"] * fs)
    b = a + round(settings["bad_duration_s"] * fs)
    valid = np.ones(n, dtype=bool)
    valid[a:b] = False
    left = delta[picks, :a][:, ::-1]
    right = delta[picks, b:]
    signed = np.stack([left[:, :trace_len], right[:, :trace_len]], axis=1) * 1e6
    trace = dict(**meta, distance_s=(np.arange(trace_len) + 0.5) / fs, signed_difference_uv=signed)
    rows = []
    for k, j in enumerate(picks):
        ch = f"ch{j+1:02d}"
        if edges is None:
            outside = retained = np.nan
        else:
            kept = valid & ~edge_mask(edges, ch, n, fs)
            retained = kept.sum() / valid.sum()
            outside = float(np.max(np.abs(delta[j, kept]))) if kept.any() else np.nan
        for side, values in (("left", left[k]), ("right", right[k])):
            row = dict(
                **meta,
                channel=ch,
                side=side,
                max_valid_v=np.max(abs(delta[j, valid])),
                retained_fraction=retained,
                max_retained_v=outside,
                mean_square_0_2_uv2=np.mean((1e6 * values[: round(2 * fs)]) ** 2),
            )
            for lo, hi, label in ((0, 0.1, "0_0p1"), (0.1, 0.5, "0p1_0p5"), (0.5, 2, "0p5_2")):
                row["rmse_" + label + "_uv"] = 1e6 * rms(values[round(lo * fs) : round(hi * fs)])
            rows.append(row)
    return rows, trace


def score_f3(cfg):
    fs = cfg.base.sfreq
    rows, traces = [], []
    clean_outputs = {}
    segment_scored = set()
    methods = [("FIR", None, True)] + [
        (f"{m}_{state}", notch_model(m, state == "on"), False)
        for m in MODELS
        for state in ("off", "on")
    ]
    for case in (c for c in input_manifest(cfg) if c["stage"] == "f3"):
        d = input_data(cfg.root, case)
        ext = external_data(cfg.root, case)
        art, scope = case["scenario"], case["scope"]
        picks = np.arange(d["x"].shape[0]) if scope == "global" else np.array([0])
        ann = annotations_for(art, scope, cfg.f3)

        def save_measure(delta, method, mode, contrast, artifact, edges=None, radius=np.nan):
            meta = dict(
                method=method,
                mode=mode,
                contrast=contrast,
                artifact=artifact,
                scope=scope,
                edge_radius_s=radius,
            )
            horizon = (
                2 if contrast == "leakage" else max(2, (radius if np.isfinite(radius) else 0) + 0.5)
            )
            sub, trace = f3_measurements(delta, meta, picks, fs, round(horizon * fs), cfg.f3, edges)
            rows.extend(sub)
            traces.append(trace)

        save_measure(
            np.atleast_2d(ext["firws_x"]) - np.atleast_2d(ext["firws_s"]),
            "FieldTrip FIR",
            "continuous",
            "leakage",
            art,
        )
        for method, model, band in methods:
            markable = method in ("FIR", "sinusoidal_regression_off", "mne_spectrum_fit_off")
            clean_tuple = {}
            for mode in (
                ("continuous", "isolated", "isolated_marked")
                if markable
                else ("continuous", "isolated")
            ):
                key = (method, scope, str(ann.description[0]), mode)
                kw = dict(
                    band=band,
                    notch=True,
                    annotations=ann,
                    isolate=mode != "continuous",
                    mark=mode == "isolated_marked",
                    model=model,
                )
                if key not in clean_outputs:
                    clean_raw, report = run_filter(d["s"], fs, **kw)
                    clean_outputs[key] = (
                        clean_raw.get_data(),
                        clean_raw.annotations,
                        report["support_radius_sec"],
                    )
                cw, edges, radius = clean_outputs[key]
                clean_tuple[mode] = (cw, edges, radius)
                contaminated, _ = run_filter(d["x"], fs, **kw)
                save_measure(contaminated.get_data() - cw, method, mode, "leakage", art)
            segment_key = (method, scope)
            if segment_key not in segment_scored:
                mode = "isolated_marked" if markable else "isolated"
                iw, edges, radius = clean_tuple[mode]
                save_measure(
                    iw - clean_tuple["continuous"][0],
                    method,
                    mode,
                    "segmentation",
                    "clean",
                    edges if markable else None,
                    radius if markable else np.nan,
                )
                segment_scored.add(segment_key)
        print("Scored F3", case["case_id"], flush=True)
    table = pd.DataFrame(rows)
    atomic_write_csv(table, cfg.root / "filter_f3_boundary.csv")
    atomic_write_pickle(traces, cfg.root / "filter_f3_traces.pkl")
    return {"F3 boundary": table}
