"""Independent checks on archived B3 arrays and comparison with a complete replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import filecmp
from functools import partial
import json
from pathlib import Path
import subprocess
import tempfile

import mne
from mne.time_frequency import psd_array_multitaper
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .ecg_config import DEFAULT, EcgConfig
from .ecg_viz import DEFAULT as VIZ_CONFIG, FIGURES
from .ecg_report import write_receipt


def _in_windows(samples, truth, sfreq, valid, masked):
    grid = np.arange(len(valid)) / sfreq
    starts = np.searchsorted(grid, truth - 0.1)
    stops = np.searchsorted(grid, truth + 0.15, side="right")
    valid_truth = np.array(
        [valid[a:b].all() for a, b in zip(starts, stops)], dtype=bool
    )
    pts = np.asarray(samples, dtype=int)
    t = pts / sfreq
    inside = (pts >= 0) & (pts < len(valid))
    if masked:
        lo = np.searchsorted(grid, t - 0.1)
        hi = np.searchsorted(grid, t + 0.15, side="right")
        inside &= np.array([valid[a:b].all() for a, b in zip(lo, hi)], dtype=bool)
        inside &= (np.ceil((t - 0.1) * sfreq) >= 0) & (
            np.floor((t + 0.15) * sfreq) < len(valid)
        )
    return truth[valid_truth], pts[inside], starts[valid_truth], stops[valid_truth]


def _matched(truth, samples, sfreq, match_ms):
    distances = np.abs(truth[:, None] - samples[None, :] / sfreq)
    return int((distances <= match_ms / 1000 + 1e-12).any(axis=1).sum())


def _audit_rep(rep, root, cfg):
    shard = root / "records" / f"rep-{rep:02}"
    local = {}
    negative = []
    peaked = []
    n_runs = 0
    n_primary_spectra = 0
    for scenario in cfg.amplitudes_uv:
        scores = pd.read_csv(
            root / "scores" / f"rep-{rep:02}" / scenario / "channels.csv"
        ).set_index(["case", "method", "channel"])
        for path in sorted((shard / scenario).iterdir()):
            meta = json.loads((path / "input_raw.json").read_text())
            with np.load(path / "input_raw.npz") as arrays:
                s, e, r, bad = (arrays[k] for k in ("clean", "ecg", "r_times", "bad"))
            raw = mne.io.read_raw_fif(
                path / "input_raw.fif", preload=True, verbose=False
            )
            x = raw.get_data()
            expected = s + e
            expected[bad] += meta["member"] * 0.0015
            np.testing.assert_array_equal(x, expected)
            if scenario == "E4":
                assert raw.annotations.duration.tolist() == [
                    2.0
                ] and raw.annotations.onset.tolist() == [29.0]
                assert tuple(raw.annotations.ch_names[0]) == (
                    () if meta["scope"] == "global" else ("ch01",)
                )
            is_primary = scenario != "E4" and (
                meta["amplitude"] == 0
                or (meta["amplitude"] == 250 and meta["polarity"] == -1)
            )
            batch = [s] if is_primary else []
            methods = list(cfg.methods(scenario))
            if scenario == "E1" and meta["amplitude"] == 0:
                assert len(r) == 0 and not e.any() and not bad.any()
            if scenario == "E1" and meta["amplitude"] == 250 and meta["polarity"] == -1:
                peaked = r
            for method in methods:
                y = np.load(path / method / "cleaned.npy", mmap_mode="r")
                event = json.loads((path / method / "run.json").read_text())["events"]
                if is_primary:
                    batch.append(y)
                for i, ch in enumerate(meta["channels"]):
                    row = scores.loc[path.name, method, ch]
                    trace = event.get(ch, {"detected": [], "corrected": []})
                    truth, pred, starts, stops = _in_windows(
                        trace["detected"], r, cfg.sfreq, ~bad[i], scenario == "E4"
                    )
                    _, corr, _, _ = _in_windows(
                        trace["corrected"], r, cfg.sfreq, ~bad[i], scenario == "E4"
                    )
                    tp = _matched(truth, pred, cfg.sfreq, cfg.match_ms)
                    corrected = _matched(truth, corr, cfg.sfreq, cfg.match_ms)
                    assert int(row.matched_corrections) == corrected and int(
                        row.corrected_beats
                    ) == len(trace["corrected"])
                    if method != "none":
                        assert (int(row.tp), int(row.fp), int(row.fn)) == (
                            tp,
                            len(pred) - tp,
                            len(truth) - tp,
                        )
                        if truth.size:
                            assert np.isclose(row.f1, 2 * tp / (len(truth) + len(pred)))
                    if r.size:
                        qmask = np.zeros(s.shape[1], bool)
                        for start, stop in zip(starts, stops):
                            qmask[start:stop] = True
                        error = y[i] - s[i]
                        attenuation = 10 * np.log10(
                            np.var(e[qmask]) / np.var(error[qmask])
                        )
                        np.testing.assert_allclose(
                            attenuation, row.atten_db, atol=1e-10
                        )
                        if scenario == "E3":
                            frac = (
                                r[:, None] + np.arange(-250, 401, 2)[None, :] / 1000
                            ) * cfg.sfreq
                            left = frac.astype(int)
                            aligned = (
                                error[left]
                                + (frac - left) * (error[left + 1] - error[left])
                            ).mean(axis=0) * 1e6
                            for value, lo, hi in [
                                (row.p_uv, -210, -110),
                                (row.t_uv, 180, 360),
                            ]:
                                section = aligned[(lo + 250) // 2 : (hi + 250) // 2 + 1]
                                np.testing.assert_allclose(
                                    value, np.sqrt(np.mean(section**2)), atol=2e-9
                                )
                        if scenario == "E4":
                            local[meta["scope"], meta["member"], method, i] = (
                                y[i],
                                x[i],
                                bad[i],
                                trace,
                                corrected,
                                attenuation,
                            )
                    n_runs += 1
            if is_primary:
                powers, f = psd_array_multitaper(
                    np.concatenate(batch),
                    cfg.sfreq,
                    fmin=4,
                    fmax=35,
                    bandwidth=cfg.bandwidth_hz,
                    low_bias=True,
                    adaptive=False,
                    normalization="full",
                    verbose=False,
                )
                powers = powers.reshape(len(batch), len(s), -1)
                for method, yp in zip(methods, powers[1:]):
                    for name, indices in (
                        ("lowfreq", (f >= 4) & (f <= 12)),
                        ("lowbeta", (f >= 13) & (f < 20)),
                        ("highbeta", (f >= 20) & (f <= 35)),
                    ):
                        # Compute dB spectra separately and integrate linear powers on the regular grid.
                        delta = np.abs(
                            10 * np.log10(yp[:, indices])
                            - 10 * np.log10(powers[0][:, indices])
                        ).mean(axis=1)
                        band_pct = (
                            yp[:, indices].sum(axis=1)
                            / powers[0][:, indices].sum(axis=1)
                            - 1
                        ) * 100
                        expected_rows = scores.loc[
                            [(path.name, method, ch) for ch in meta["channels"]]
                        ]
                        np.testing.assert_allclose(
                            delta, expected_rows[name + "_mae_db"], atol=1e-10
                        )
                        np.testing.assert_allclose(
                            band_pct, expected_rows[name + "_power_pct"], atol=1e-10
                        )
                        if (
                            meta["amplitude"] == 0
                            and method != "none"
                            and name != "lowfreq"
                        ):
                            negative.append((method, name, float(np.median(delta))))
                    n_primary_spectra += len(s)
    pairs = []
    for scope in ("global", "ch01"):
        for method in cfg.methods("E4"):
            passed = [True, True, True]
            for i in range(len(cfg.channels)):
                yp, xp, bad, ep, cp, ap = local[scope, 1, method, i]
                ym, xm, _, em, cm, am = local[scope, -1, method, i]
                passed[0] &= np.array_equal(xp[bad], yp[bad]) and np.array_equal(
                    xm[bad], ym[bad]
                )
                passed[1] &= (
                    np.array_equal(yp[~bad], ym[~bad])
                    and ep["detected"] == em["detected"]
                    and ep["corrected"] == em["corrected"]
                )
                if bad.any():
                    passed[2] &= min(cp, cm) > 0 and min(ap, am) > 0
                else:
                    ref = shard / "E1" / "e1_250_neg" / method / "cleaned.npy"
                    passed[1] &= np.array_equal(yp, np.load(ref, mmap_mode="r")[i])
            pairs.extend(
                (method, scope, check, int(status))
                for check, status in zip(
                    ("preservation", "isolation", "cleaning"), passed
                )
            )
    return (
        negative,
        pairs,
        n_runs,
        n_primary_spectra,
        len(peaked),
        int(np.count_nonzero((peaked >= 29) & (peaked < 31))),
    )


def verify(root, replay, cfg, workers):
    inputs = sorted(root.glob("ecg_*.csv"))
    for path in [*inputs, root / "ecg_representative_traces.pkl"]:
        if not filecmp.cmp(path, replay / path.name, shallow=False):
            raise ValueError(f"Replay differs: {path.name}")
    book = "ecg_benchmark_summary.xlsx"
    a, b = (
        load_workbook(p / book, read_only=True, data_only=True) for p in (root, replay)
    )
    assert a.sheetnames == b.sheetnames
    for name in a.sheetnames:
        assert list(a[name].values) == list(b[name].values), name
    a.close()
    b.close()
    pages = {}
    with tempfile.TemporaryDirectory() as tmp:
        for figure in FIGURES:
            for label, path in (("a", root), ("b", replay)):
                subprocess.run(
                    [
                        "pdftoppm",
                        "-singlefile",
                        "-r",
                        "120",
                        "-png",
                        str(path / "figures" / (figure + ".pdf")),
                        str(Path(tmp) / label),
                    ],
                    check=True,
                )
            assert filecmp.cmp(
                Path(tmp) / "a.png", Path(tmp) / "b.png", shallow=False
            ), figure
            pages[figure] = "pixel-identical at 120 dpi"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(
            pool.map(partial(_audit_rep, root=root, cfg=cfg), cfg.replicates)
        )
    negative = (
        pd.DataFrame(
            [r for x in results for r in x[0]], columns=["method", "band", "value"]
        )
        .groupby(["method", "band"])
        .value.median()
        .sort_index()
    )
    saved = (
        pd.read_csv(root / "ecg_e1_negative_control.csv")
        .set_index(["method", "band"])
        .sort_index()
    )
    np.testing.assert_allclose(negative, saved.median_db, atol=1e-10)
    np.testing.assert_array_equal(negative <= cfg.beta_limit_db, saved.pass_gate)
    pairs = (
        pd.DataFrame(
            [r for x in results for r in x[1]],
            columns=["method", "scope", "check", "passed"],
        )
        .groupby(["method", "scope", "check"])
        .passed.sum()
        .sort_index()
    )
    matrix = (
        pd.read_csv(root / "ecg_e4_matrix.csv")
        .set_index(["method", "scope", "check"])
        .sort_index()
    )
    np.testing.assert_array_equal(matrix.n_pass, pairs)
    np.testing.assert_array_equal(matrix.pass_gate, pairs == len(cfg.replicates))
    return dict(
        replicates=cfg.replicates,
        channel_runs=sum(x[2] for x in results),
        primary_channel_spectra_independently_checked=sum(x[3] for x in results),
        r_peaks=sum(x[4] for x in results),
        bad_center_counts=[x[5] for x in results],
        replay_csvs=[p.name for p in inputs],
        workbook_sheets=a.sheetnames,
        figures=pages,
        negative_gate_count=len(negative),
        masking_gate_count=len(pairs),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--replay-root", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--viz-config", type=Path, default=VIZ_CONFIG)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    cfg = EcgConfig.load(a.config)
    report = verify(a.output_root, a.replay_root, cfg, a.workers)
    with (a.output_root / "verification.json").open("x") as out:
        json.dump(report, out, indent=2)
    write_receipt(a.output_root, cfg, a.config, a.viz_config, report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
