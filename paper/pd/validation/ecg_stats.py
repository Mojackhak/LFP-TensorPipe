"""Acquire formal ECG runs, score saved arrays and assemble replicate summaries."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
import json
import logging
from pathlib import Path
import tempfile
import warnings

import mne
import numpy as np
import pandas as pd

from lfptensorpipe.ground_truth.common import export_gt_bundle
from lfptensorpipe.ground_truth.ecg import (
    conditions,
    e2_modulation,
    generate_b3_base_lfp,
    generate_ecg_case,
    generate_heartbeat_train,
    unit_ecg_train,
)
from lfptensorpipe.preproc.ecg_remover import raw_call_ecgremover
from .ecg_config import DEFAULT, EcgConfig
from .ecg_score import (
    REL_MS,
    event_scores,
    mask_checks,
    spectral_scores,
    spectrum,
    valid_spans,
    waveform_scores,
)

EVENT_COLUMNS = [
    "scenario",
    "replicate",
    "case",
    "method",
    "channel",
    "event",
    "sample",
    "time_s",
    "eligible",
    "truth_id",
    "delta_ms",
]


@contextmanager
def _new_shard(target):
    """Publish complete scenario/replicate output and protect existing results."""
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        data = Path(tmp) / "data"
        data.mkdir()
        yield data
        data.rename(target)


def _raw(data, cfg, case):
    info = mne.create_info(cfg.channels, cfg.sfreq, ch_types="dbs")
    raw = mne.io.RawArray(data, info, verbose=False)
    if case.scenario == "E4":
        scope = [] if case.scope == "global" else [cfg.channels[0]]
        raw.set_annotations(
            mne.Annotations([29.0], [2.0], ["BAD_ecg_benchmark"], ch_names=[scope])
        )
    return raw


def acquire(task, cfg, root):
    rep, scenario = task
    mne.set_log_level("ERROR")
    logging.getLogger("lfptensorpipe.preproc.ecg_remover").setLevel(logging.ERROR)
    n = round(cfg.duration * cfg.sfreq)
    base = generate_b3_base_lfp(cfg.seed, rep, cfg.channels, cfg.sfreq, n)
    times = generate_heartbeat_train(cfg.seed, rep, cfg.sfreq, cfg.duration)
    modulation = e2_modulation(cfg.seed, rep, times) if scenario == "E2" else None
    unit = unit_ecg_train(
        times, cfg.sfreq, n, full=scenario == "E3", modulation=modulation
    )
    shard = root / "records" / f"rep-{rep:02}" / scenario
    with _new_shard(shard) as output:
        for case in conditions(scenario, cfg.amplitudes_uv[scenario]):
            data, ecg, truth, mask = generate_ecg_case(
                case, base, unit, times, cfg.sfreq
            )
            raw = _raw(data, cfg, case)
            path = output / case.name
            params = {
                "seed": cfg.seed,
                "replicate": rep,
                "sfreq": cfg.sfreq,
                "channels": cfg.channels,
                "duration": cfg.duration,
                "units": "V",
                "additional_highpass": False,
                **asdict(case),
            }
            arrays = {"clean": base, "ecg": ecg, "r_times": truth, "bad": mask}
            if modulation is not None:
                arrays["modulation"] = modulation
            export_gt_bundle(
                path,
                "input_raw",
                metadata=params,
                arrays=arrays,
                raw=raw,
                extra_mat_fields={"r_times": truth, "bad": mask},
                fif_format="double",
            )
            for label, (method, kwargs) in cfg.methods(scenario).items():
                location = path / label
                location.mkdir()
                events = {}
                diagnostics = {}
                if method == "none":
                    y = data
                else:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", RuntimeWarning)
                        result, _ = raw_call_ecgremover(
                            raw,
                            method,
                            cfg.channels,
                            verbose=False,
                            _events_out=events,
                            _diagnostics_out=diagnostics,
                            **kwargs,
                        )
                    y = result.get_data()
                    diagnostics["warnings"] = sorted({str(w.message) for w in caught})
                np.save(location / "cleaned.npy", y, allow_pickle=False)
                (location / "run.json").write_text(
                    json.dumps(
                        {
                            "method": method,
                            "overrides": kwargs,
                            "events": events,
                            "diagnostics": diagnostics,
                        },
                        allow_nan=False,
                    )
                )
    return f"acquired {scenario} replicate {rep:02}"


def _trace_rows(key, cfg, truth, base, x, y, mean_trace, y_psd, clean_psd, input_psd):
    scenario = key["scenario"]
    center = truth[np.argmin(abs(truth - 30))]
    t = np.arange(len(y)) / cfg.sfreq - center
    lo, hi = (-0.10, 0.15) if scenario == "E1" else (-0.25, 0.40)
    selection = (t >= lo) & (t <= hi)
    rows = []

    def append(view, method, axis, values):
        rows.append(
            {
                "scenario": scenario,
                "method": method,
                "view": view,
                "value": pd.Series(values, index=axis),
                "true_r_s": center,
            }
        )

    def waveform(method, arr, psd):
        append("wave", method, t[selection] * 1000, arr[selection] * 1e6)
        freq, p = psd
        append("psd", method, freq, 10 * np.log10(p * 1e12))

    label = key["method"]
    if label == "none":
        waveform("clean", base, clean_psd)
        waveform(label, x, input_psd)
        if scenario == "E3":
            append("residual", "clean", REL_MS, np.zeros_like(REL_MS, dtype=float))
    else:
        waveform(label, y, y_psd)
    if mean_trace is not None:
        append("residual", label, REL_MS, mean_trace)
    return rows


def _score_case(case, case_path, cfg, rep, clean_spectra):
    meta = json.loads((case_path / "input_raw.json").read_text())
    if (
        meta["seed"],
        meta["replicate"],
        meta["sfreq"],
        meta["duration"],
        meta["channels"],
    ) != (cfg.seed, rep, cfg.sfreq, cfg.duration, cfg.channels):
        raise ValueError(
            f"Input geometry or seed differs from the archived case: {case_path}"
        )
    with np.load(case_path / "input_raw.npz") as truth_file:
        base, ecg, truth, mask = (
            truth_file[name] for name in ("clean", "ecg", "r_times", "bad")
        )
    raw = mne.io.read_raw_fif(case_path / "input_raw.fif", preload=True, verbose=False)
    x = raw.get_data()
    channels, event_rows, traces = [], [], []
    inputs = {}
    for label in cfg.methods(case.scenario):
        path = case_path / label
        y = np.load(path / "cleaned.npy", mmap_mode="r")
        run = json.loads((path / "run.json").read_text())
        diags = {
            d["channel"]: d for d in run["diagnostics"].get("channel_diagnostics", [])
        }
        for i, ch in enumerate(meta["channels"]):
            key = dict(
                scenario=case.scenario,
                replicate=rep,
                case=case.name,
                method=label,
                channel=ch,
            )
            events = run["events"].get(ch, {})
            row, rows, good = event_scores(
                truth,
                events,
                cfg.sfreq,
                mask[i],
                case.scenario == "E4",
                case.amplitude,
                cfg.match_ms,
                label != "none",
            )
            event_rows.extend([(*key.values(), *entry) for entry in rows])
            diag = diags.get(ch, {})
            row.update(
                candidate_beats=diag.get("candidate_beats"),
                eligible_beats=diag.get("eligible_beats"),
                skipped_logged=diag.get("bad_overlap_skipped_beats"),
                unchanged_reason=diag.get("unchanged_reason", ""),
            )
            if label != "none":
                if (
                    row["rejected_unique"] != row["skipped_logged"]
                    or row["corrected_beats"] != diag["corrected_beats"]
                ):
                    raise ValueError(
                        f"Production event audit disagrees with diagnostics: {key}"
                    )
            waves, mean_trace = waveform_scores(
                y[i],
                base[i],
                ecg,
                truth,
                good,
                mask[i],
                cfg.sfreq,
                case.scenario == "E3",
            )
            spans = valid_spans(mask[i])
            span_key = (ch, tuple((s.start, s.stop) for s in spans))
            if span_key not in clean_spectra:
                clean_spectra[span_key] = [
                    spectrum(base[i, s], cfg.sfreq, cfg.bandwidth_hz) for s in spans
                ]
            ref_spec = clean_spectra[span_key]
            if ch not in inputs:
                if np.array_equal(x[i], base[i]):
                    inputs[ch] = ref_spec
                else:
                    inputs[ch] = [
                        spectrum(x[i, s], cfg.sfreq, cfg.bandwidth_hz) for s in spans
                    ]
            if np.array_equal(y[i], x[i]):
                out_spec = inputs[ch]
            else:
                out_spec = [
                    spectrum(y[i, s], cfg.sfreq, cfg.bandwidth_hz) for s in spans
                ]
            spec = spectral_scores(out_spec, ref_spec, spans)
            channels.append(
                {
                    **key,
                    "amplitude_uv": case.amplitude,
                    "polarity": case.polarity,
                    "scope": case.scope,
                    "member": case.member,
                    **row,
                    **waves,
                    **spec,
                }
            )
            if (
                rep == 0
                and i == 0
                and case.amplitude == 250
                and case.polarity == -1
                and case.scenario in ("E1", "E3")
            ):
                traces.extend(
                    _trace_rows(
                        key,
                        cfg,
                        truth,
                        base[i],
                        x[i],
                        y[i],
                        mean_trace,
                        out_spec[0],
                        ref_spec[0],
                        inputs[ch][0],
                    )
                )
    return channels, event_rows, traces


def _contracts(cases, record_dir, rows, cfg, rep):
    result = []
    index = {(r["case"], r["method"], r["channel"]): r for r in rows}
    for scope in ("global", "ch01"):
        pair = [case for case in cases if case.scope == scope]
        plus, minus = (record_dir / case.name for case in pair)
        xp, xm = (
            mne.io.read_raw_fif(
                p / "input_raw.fif", preload=True, verbose=False
            ).get_data()
            for p in (plus, minus)
        )
        with np.load(plus / "input_raw.npz") as archive:
            mask = archive["bad"]
        ref = record_dir.parent / "E1" / f"e1_{pair[0].amplitude}_neg"
        reference_x = (
            np.load(ref / "none/cleaned.npy", mmap_mode="r")
            if scope == "ch01"
            else None
        )
        for label in cfg.methods("E4"):
            yp, ym = (
                np.load(p / label / "cleaned.npy", mmap_mode="r") for p in (plus, minus)
            )
            ep, em = (
                json.loads((p / label / "run.json").read_text())["events"]
                for p in (plus, minus)
            )
            reference = (
                np.load(ref / label / "cleaned.npy", mmap_mode="r")
                if scope == "ch01"
                else None
            )
            for i, ch in enumerate(cfg.channels):
                metrics = [index[c.name, label, ch] for c in pair]
                annotated = bool(mask[i].any())
                control = None if annotated else reference[i]
                if control is not None and not np.array_equal(xp[i], reference_x[i]):
                    raise ValueError("Unannotated reference input mismatch")
                preserve, isolate, clean = mask_checks(
                    yp[i],
                    ym[i],
                    xp[i],
                    xm[i],
                    mask[i],
                    ep[ch],
                    em[ch],
                    control,
                    metrics,
                )
                result.append(
                    dict(
                        replicate=rep,
                        scope=scope,
                        method=label,
                        channel=ch,
                        annotated=annotated,
                        preservation=preserve if annotated else None,
                        isolation=isolate,
                        cleaning=clean if annotated else None,
                        eligible_truth=metrics[0]["n_valid_truth"],
                        true_centers_bad=metrics[0]["n_truth_center_bad"],
                        true_windows_bad=metrics[0]["n_truth_window_bad"],
                        plus_matched=metrics[0]["matched_corrections"],
                        minus_matched=metrics[1]["matched_corrections"],
                        plus_corrected=metrics[0]["corrected_beats"],
                        minus_corrected=metrics[1]["corrected_beats"],
                        plus_atten_db=metrics[0]["atten_db"],
                        minus_atten_db=metrics[1]["atten_db"],
                        plus_skipped=metrics[0]["skipped_logged"],
                        minus_skipped=metrics[1]["skipped_logged"],
                        plus_reason=metrics[0]["unchanged_reason"],
                        minus_reason=metrics[1]["unchanged_reason"],
                    )
                )
    return result


def score(task, cfg, root, products):
    rep, scenario = task
    mne.set_log_level("ERROR")
    source = root / "records" / f"rep-{rep:02}" / scenario
    target = products / "scores" / f"rep-{rep:02}" / scenario
    cases = list(conditions(scenario, cfg.amplitudes_uv[scenario]))
    all_rows, all_events, all_traces = [], [], []
    clean_spectra = {}
    with _new_shard(target) as out:
        for case in cases:
            rows, events, traces = _score_case(
                case, source / case.name, cfg, rep, clean_spectra
            )
            all_rows.extend(rows)
            all_events.extend(events)
            all_traces.extend(traces)
        pd.DataFrame(all_rows).to_csv(out / "channels.csv", index=False)
        pd.DataFrame(all_events, columns=EVENT_COLUMNS).to_csv(
            out / "events.csv", index=False
        )
        if all_traces:
            pd.DataFrame(all_traces).to_pickle(out / "traces.pkl")
        if scenario == "E4":
            pd.DataFrame(_contracts(cases, source, all_rows, cfg, rep)).to_csv(
                out / "contracts.csv", index=False
            )
    return f"scored {scenario} replicate {rep:02}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["acquire", "score", "summarize"])
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--products-root",
        type=Path,
        help="Independent scores and reports from the input archive",
    )
    parser.add_argument("--scenario", choices=("E1", "E2", "E3", "E4"), action="append")
    parser.add_argument("--replicate", type=int, action="append")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    cfg = EcgConfig.load(args.config)
    root = args.output_root or cfg.output_root
    products = args.products_root or root
    scenarios = args.scenario or list(cfg.amplitudes_uv)
    reps = args.replicate or cfg.replicates
    if (
        args.workers < 1
        or len(set(reps)) != len(reps)
        or not set(reps).issubset(cfg.replicates)
    ):
        parser.error(
            "Use positive worker counts and distinct configured replicate IDs."
        )
    if len(set(scenarios)) != len(scenarios):
        parser.error("Select each scenario once.")
    if args.stage == "summarize":
        from .ecg_report import summarize

        summarize(cfg, root, products, reps, scenarios)
        return
    tasks = [(rep, scenario) for rep in reps for scenario in scenarios]
    worker = (
        partial(acquire, cfg=cfg, root=root)
        if args.stage == "acquire"
        else partial(score, cfg=cfg, root=root, products=products)
    )
    if args.workers == 1:
        for task in tasks:
            print(worker(task), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for message in pool.map(worker, tasks):
                print(message, flush=True)


if __name__ == "__main__":
    main()
