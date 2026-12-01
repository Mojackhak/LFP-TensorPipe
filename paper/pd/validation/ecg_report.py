"""Aggregate channel scores at the paired replicate level and export the B3 workbook."""

from pathlib import Path
from dataclasses import asdict
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import tempfile

import pandas as pd
from lfptensorpipe.preproc.ecg_remover import (
    PerceiveConfig,
    SvdConfig,
    TemplateFitConfig,
)

from .ecg_score import PSD_KEYS

GROUP = ["scenario", "amplitude_uv", "polarity", "scope", "member", "method"]
METRICS = [
    "precision",
    "recall",
    "f1",
    "atten_db",
    *PSD_KEYS,
    "qrs_nrmse",
    "qrs_r",
    "inter_nrmse",
    "inter_r",
    "p_uv",
    "t_uv",
    "false_corrections_per_min",
    "false_corrections",
    "false_detections",
    "corrected_beats",
    "matched_corrections",
]
CHECKS = ["preservation", "isolation", "cleaning"]


def gate_tables(data, contracts, cfg):
    negative = data[
        (data.scenario == "E1") & (data.amplitude_uv == 0) & (data.method != "none")
    ]
    seeds = negative.groupby(["method", "replicate"])[
        ["lowbeta_mae_db", "highbeta_mae_db"]
    ].median()
    negative_rows = []
    for method, group in seeds.groupby(level="method"):
        for col in group.columns:
            s = group[col]
            value = s.median()
            negative_rows.append(
                dict(
                    method=method,
                    band=col.split("_")[0],
                    median_db=value,
                    q25_db=s.quantile(0.25),
                    q75_db=s.quantile(0.75),
                    n_replicates=s.count(),
                    limit_db=cfg.beta_limit_db,
                    pass_gate=bool(
                        s.count() == len(cfg.replicates) and value <= cfg.beta_limit_db
                    ),
                )
            )
    pair_rows = []
    for keys, group in contracts.groupby(["method", "scope", "replicate"]):
        for check in CHECKS:
            applicable = group if check == "isolation" else group[group.annotated]
            failures = applicable.loc[
                ~applicable[check].astype(bool), "channel"
            ].tolist()
            zero = applicable[
                (applicable.plus_corrected == 0) | (applicable.minus_corrected == 0)
            ]
            pair_rows.append(
                dict(
                    method=keys[0],
                    scope=keys[1],
                    replicate=keys[2],
                    check=check,
                    passed=not failures,
                    n_channels=len(applicable),
                    failed_channels=",".join(failures),
                    zero_correction_channels=",".join(zero.channel)
                    if check == "cleaning"
                    else "",
                )
            )
    pair = pd.DataFrame(pair_rows)
    matrix = []
    if len(pair):
        for keys, group in pair.groupby(["method", "scope", "check"]):
            matrix.append(
                dict(
                    method=keys[0],
                    scope=keys[1],
                    check=keys[2],
                    n_pass=int(group.passed.sum()),
                    n_pairs=len(group),
                    target=len(cfg.replicates),
                    pass_gate=bool(
                        group.passed.all() and len(group) == len(cfg.replicates)
                    ),
                    zero_correction_pairs=int(
                        group.zero_correction_channels.ne("").sum()
                    ),
                )
            )
    return pd.DataFrame(negative_rows), pair, pd.DataFrame(matrix)


def summarize(cfg, root, products, reps, scenarios):
    frames = []
    trace_frames = []
    contract_frames = []
    event_files = []
    for rep in reps:
        for scenario in scenarios:
            directory = products / "scores" / f"rep-{rep:02}" / scenario
            frames.append(pd.read_csv(directory / "channels.csv"))
            event_files.append(directory / "events.csv")
            if scenario == "E4":
                contract_frames.append(
                    pd.read_csv(
                        directory / "contracts.csv",
                        dtype={k: "boolean" for k in CHECKS},
                    )
                )
            if rep == 0 and scenario in ("E1", "E3"):
                trace_frames.append(pd.read_pickle(directory / "traces.pkl"))
    data = pd.concat(frames, ignore_index=True)
    contracts = (
        pd.concat(contract_frames, ignore_index=True)
        if contract_frames
        else pd.DataFrame(columns=["method", "scope", "replicate"])
    )
    seeds = data.groupby([*GROUP, "replicate"], as_index=False)[METRICS].median()
    long = seeds.melt(id_vars=[*GROUP, "replicate"], var_name="metric")
    aggregate = long.groupby([*GROUP, "metric"]).value
    summary = (
        aggregate.agg(median="median", n_seeds="count")
        .join(
            aggregate.quantile([0.25, 0.75])
            .unstack()
            .rename(columns={0.25: "q25", 0.75: "q75"})
        )
        .reset_index()
    )
    negative, pair, matrix = gate_tables(data, contracts, cfg)
    counts = data.groupby(["scenario", "method"], as_index=False).agg(
        channel_runs=("channel", "size"),
        unchanged_channel_runs=("corrected_beats", lambda s: int(s.eq(0).sum())),
    )
    reasons = (
        data[data.unchanged_reason.notna()]
        .groupby(["scenario", "method", "unchanged_reason"])
        .size()
        .reset_index(name="channel_runs")
    )
    stems = {
        "E1": "ecg_e1_severity",
        "E2": "ecg_e2_drift",
        "E3": "ecg_e3_pqrst",
        "E4": "ecg_e4_channels",
    }
    with tempfile.TemporaryDirectory(dir=products) as tmp:
        dest = Path(tmp)
        for scenario in scenarios:
            data[data.scenario == scenario].to_csv(
                dest / (stems[scenario] + ".csv"), index=False
            )
        if len(contracts):
            contracts.to_csv(dest / "ecg_e4_contracts.csv", index=False)
        if trace_frames:
            pd.concat(trace_frames, ignore_index=True).to_pickle(
                dest / "ecg_representative_traces.pkl"
            )
        with (dest / "ecg_beat_events.csv").open("wb") as out:
            for i, path in enumerate(event_files):
                with path.open("rb") as source:
                    header = source.readline()
                    if i == 0:
                        out.write(header)
                    shutil.copyfileobj(source, out)
        summary.to_csv(dest / "ecg_metric_summary.csv", index=False)
        pair.to_csv(dest / "ecg_e4_pairs.csv", index=False)
        matrix.to_csv(dest / "ecg_e4_matrix.csv", index=False)
        negative.to_csv(dest / "ecg_e1_negative_control.csv", index=False)
        seeds.to_csv(dest / "ecg_seed_medians.csv", index=False)
        with pd.ExcelWriter(
            dest / "ecg_benchmark_summary.xlsx", engine="openpyxl"
        ) as writer:
            for name, df in (
                ("E1_negative_control", negative),
                ("E4_matrix", matrix),
                ("metric_summary", summary),
                ("E4_seed_pairs", pair),
                ("coverage", counts),
                ("unchanged_reasons", reasons),
                ("seed_medians", seeds),
            ):
                df.to_excel(writer, sheet_name=name, index=False)
                sheet = writer.sheets[name]
                sheet.freeze_panes = "A2"
                sheet.auto_filter.ref = sheet.dimensions
                for column in sheet.columns:
                    sheet.column_dimensions[column[0].column_letter].width = min(
                        65,
                        max(
                            12,
                            len(str(column[0].value)) + 3,
                            max(
                                (
                                    len(str(c.value))
                                    for c in column[1:25]
                                    if isinstance(c.value, str)
                                ),
                                default=0,
                            )
                            + 2,
                        ),
                    )
        files = list(dest.iterdir())
        for file in files:
            if (products / file.name).exists():
                raise FileExistsError(products / file.name)
        for file in files:
            file.rename(products / file.name)
    print(
        f"Summarized {len(data)} channel runs, {len(matrix)} contract cells and {len(seeds)} replicate rows."
    )


def write_receipt(root, cfg, computation_config, visualization_config, audit):
    """Publish the independently checked readout and inventory of the completed archive."""
    from .ecg_viz import FIGURES

    base = Path(__file__).resolve().parents[3]
    provenance = root / "provenance"
    provenance.mkdir()
    sources = [
        Path("pyproject.toml"),
        Path("paper/pd/README.md"),
        Path("src/lfptensorpipe/preproc/ecg_remover.py"),
        Path("paper/pd/viz/visualpaper.py"),
    ]
    sources += [
        Path("src/lfptensorpipe/ground_truth") / n
        for n in ("common.py", "ecg.py")
    ]
    sources += [
        p.relative_to(base) for p in (base / "paper/pd/validation").glob("ecg_*.py")
    ]
    local_sources = (
        Path("paper/pd/tests/test_ecg_validation.py"),
        Path("tests/paper/revision/ecg_benchmark_plan.md"),
    )
    sources.extend(rel for rel in local_sources if (base / rel).is_file())
    for rel in sources:
        dest = provenance / "source" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base / rel, dest)
    shutil.copy2(computation_config, provenance / "ecg_benchmark.yaml")
    shutil.copy2(visualization_config, provenance / "ecg_validation.yaml")
    defaults = {
        "template": asdict(TemplateFitConfig()),
        "svd": asdict(SvdConfig()),
        "perceive": asdict(PerceiveConfig()),
    }
    settings = {
        s: {
            label: {**defaults.get(m, {}), **overrides}
            for label, (m, overrides) in cfg.methods(s).items()
        }
        for s in cfg.amplitudes_uv
    }
    versions = {
        p: importlib.metadata.version(p)
        for p in (
            "numpy",
            "scipy",
            "mne",
            "pandas",
            "matplotlib",
            "PyYAML",
            "openpyxl",
            "pypdf",
        )
    }
    runtime = dict(
        base_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=base, text=True
        ).strip(),
        python=sys.version,
        executable=sys.executable,
        platform=platform.platform(),
        packages=versions,
        seed=cfg.seed,
        replicates=cfg.replicates,
        method_settings=settings,
    )
    (provenance / "runtime.json").write_text(json.dumps(runtime, indent=2))
    negatives = pd.read_csv(root / "ecg_e1_negative_control.csv").set_index(
        ["method", "band"]
    )
    metrics = pd.read_csv(root / "ecg_metric_summary.csv")
    matrix = pd.read_csv(root / "ecg_e4_matrix.csv").set_index(
        ["method", "scope", "check"]
    )
    failures = pd.read_csv(
        root / "ecg_e4_contracts.csv", dtype={k: "boolean" for k in CHECKS}
    )

    def value(s, amp, m, metric, pol=-1):
        frame = metrics[
            (metrics.scenario == s)
            & (metrics.amplitude_uv == amp)
            & (metrics.polarity == pol)
            & (metrics.method == m)
            & (metrics.metric == metric)
        ]
        row = frame.iloc[0]
        return (
            f"{row['median']:.3f} [{row.q25:.3f}, {row.q75:.3f}]"
            if row.n_seeds
            else "N/A"
        )

    lines = [
        "# B3 synthetic ECG removal benchmark",
        "",
        f"The 500 Hz study used seed {cfg.seed} and {len(cfg.replicates)} paired 60-second, eight-channel replicates. The archive contains {len(list((root / 'records').glob('rep-*/*/*/input_raw.json')))} inputs and {audit['channel_runs']:,} channel-level method runs. Results are medians across replicates after taking the median across channels within each replicate. Brackets give the interquartile range.",
        "",
        "## Clean-input control",
        "",
        "At 0 µV, each method must meet the 0.5 dB limit in each beta band. All applied corrections in this condition are false.",
        "",
        "| Method | Low beta error (dB) | High beta error (dB) | Corrections/channel/min | Overall gate |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for m in defaults:
        low, high = (negatives.loc[m, b] for b in ("lowbeta", "highbeta"))
        status = "Pass" if low.pass_gate and high.pass_gate else "Fail"
        lines.append(
            f"| {m} | {low.median_db:.3f} | {high.median_db:.3f} | {value('E1', 0, m, 'false_corrections_per_min', 0)} | {status} |"
        )
    lines += [
        "",
        "## Stationary and drifting QRS at 250 µV",
        "",
        "The stationary comparison uses negative R polarity. QRS attenuation includes residual ECG and error introduced into the underlying LFP.",
        "",
        "| Scenario | Method | R-peak F1 | QRS attenuation (dB) | Low beta error (dB) | High beta error (dB) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for s in ("E1", "E2"):
        for m in cfg.methods(s):
            values = [
                value(s, 250, m, k)
                for k in ("f1", "atten_db", "lowbeta_mae_db", "highbeta_mae_db")
            ]
            lines.append("| " + " | ".join([s, m, *values]) + " |")
    lines += [
        "",
        "## Full PQRST at 250 µV",
        "",
        "Direct P and T scores are the RMS of the mean true-R-aligned recovery error in their respective windows. Wide QRS and wide PQRST have identical epoch widths.",
        "",
        "| Method/configuration | 4–12 Hz error (dB) | P residual (µV) | T residual (µV) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for m in cfg.methods("E3"):
        lines.append(
            "| "
            + " | ".join(
                [
                    m,
                    *[
                        value("E3", 250, m, k)
                        for k in ("lowfreq_mae_db", "p_uv", "t_uv")
                    ],
                ]
            )
            + " |"
        )
    lines += [
        "",
        "## E4 paired checks",
        "",
        "Each cell requires all 20 pairs to pass. A pair passes only if every applicable channel passes in both members.",
        "",
        "| Method | Mask scope | Preservation | Isolation | Valid-beat cleaning |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for m in defaults:
        for scope in ("global", "ch01"):
            row = [matrix.loc[m, scope, k] for k in CHECKS]
            lines.append(
                "| "
                + " | ".join([m, scope, *[f"{x.n_pass}/{x.n_pairs}" for x in row]])
                + " |"
            )
    for row in failures.loc[
        failures.annotated & ~failures.cleaning.fillna(True)
    ].itertuples():
        lines.append(
            f"\nReplicate {row.replicate}, {row.scope} mask, {row.channel}, {row.method}: {row.plus_reason} "
            f"Matched corrections (+/−) {row.plus_matched}/{row.minus_matched}. QRS attenuation (+/−) {row.plus_atten_db:.3f}/{row.minus_atten_db:.3f} dB."
        )
    lines += [
        "",
        "## Replay and archived evidence",
        "",
        f"The independent audit checked event counts, F1 and QRS attenuation against archived sample arrays. The public MNE multitaper calculation cross-checked {audit['primary_channel_spectra_independently_checked']:,} channel spectra for the nominal 250 µV comparisons and the clean control. Both gates were recalculated from the arrays. Full replay reproduced the CSVs, workbook sheets, representative traces and rendered figures.",
        "",
        "[Summary workbook](ecg_benchmark_summary.xlsx) · [Gate matrix](ecg_e4_matrix.csv) · [All metrics and IQRs](ecg_metric_summary.csv) · [Verification](verification.json) · [File inventory](manifest/outputs.csv)",
        "",
        " · ".join(f"[{n}](figures/{n}.pdf)" for n in FIGURES),
        "",
    ]
    (root / "RESULTS.md").write_text("\n".join(lines))
    directory = root / "manifest"
    directory.mkdir(exist_ok=True)
    entries = [
        {"path": str(p.relative_to(root)), "bytes": p.stat().st_size}
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.parent != directory
    ]
    pd.DataFrame(entries).to_csv(directory / "outputs.csv", index=False)
