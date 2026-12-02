"""Run stage-scoped Filter scores and assemble the workbook and acceptance receipt."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import mne
import pandas as pd
from .filter_f2 import part_settings, score_f2
from .filter_band_boundary import score_f1, score_f3
from .filter_equivalence import score_f4
from .filter_io import input_manifest
from .sync_config import atomic_write_csv, guard_planned_outputs
from .filter_reporting import transfer_metrics, runtime_summary, results_text

FILES = {
    "f1": ["filter_f1_bandpass.csv", "filter_f1_response.pkl"],
    "f2": [
        "filter_f2_line_noise_replicates.csv",
        "filter_f2_line_noise.csv",
        "filter_f2_runtime.csv",
        "filter_f2_paired_seeds.csv",
        "filter_f2_paired_contrasts.csv",
        "filter_f2_traces.pkl",
    ],
    "f3": ["filter_f3_boundary.csv", "filter_f3_traces.pkl"],
    "f4": ["filter_f4_equivalence.csv", "filter_f4_traces.pkl"],
}
SHEETS = {
    "F1 bandpass": "filter_f1_bandpass.csv",
    "F2 methods": "filter_f2_line_noise.csv",
    "F2 paired contrasts": "filter_f2_paired_contrasts.csv",
    "F2 runtimes": "filter_f2_runtime.csv",
    "F3 boundary": "filter_f3_boundary.csv",
    "F4 equivalence": "filter_f4_equivalence.csv",
}


def stage_key(cfg, stage, inputs, refs):
    key = {
        "inputs": [[c["case_id"], c["input_key"]] for c in inputs if c["stage"] == stage],
        "mne": mne.__version__,
    }
    if stage in ("f1", "f2", "f3"):
        key["fieldtrip"] = refs["fieldtrip_commit"]
    if stage in ("f2", "f4"):
        key["cleanline"] = refs["cleanline_commit"]
    if stage == "f4":
        key["removepli"] = refs["removepli_commit"]
    if stage == "f2":
        key["primary"] = sorted(cfg.f2["primary"])
        key["native_settings"] = part_settings(cfg, "native")
        key["external_settings"] = part_settings(cfg, "external")
    return key


def summarize(cfg):
    tables = {sheet: pd.read_csv(cfg.root / file) for sheet, file in SHEETS.items()}
    f1 = tables["F1 bandpass"]
    f3 = tables["F3 boundary"]
    f4 = tables["F4 equivalence"]
    f2 = tables["F2 paired contrasts"]
    mne_max = f1.loc[f1.method == "TensorPipe", "max_complex_error"].max()
    f1_lag = (
        f1[f1.method.isin(["TensorPipe", "FieldTrip FIR"])][
            ["lag_vs_clean_samples", "lag_vs_tensorpipe_samples"]
        ]
        .abs()
        .to_numpy()
        .max()
    )
    leak = f3[
        (f3.contrast == "leakage") & (f3["mode"].str.startswith("isolated"))
    ].max_valid_v.max()
    seg = f3[(f3.contrast == "segmentation") & (f3.method == "FIR")].max_retained_v.max()
    acceptance = pd.DataFrame(
        [
            ("F1 centered impulse", mne_max, 1e-10, mne_max <= 1e-10),
            ("F1 FIR lag (samples)", f1_lag, 0, f1_lag == 0),
            ("F3 isolated leakage (V)", leak, 0, leak == 0),
            ("F3 FIR retained segmentation error (V)", seg, 1e-15, seg <= 1e-15),
            ("F4 failed checks", int((~f4.passed).sum()), 0, bool(f4.passed.all())),
        ],
        columns=["check", "observed", "upper_bound", "passed"],
    )
    transfer = transfer_metrics(pd.read_pickle(cfg.root / "filter_f1_response.pkl"))
    timings = runtime_summary(tables["F2 runtimes"])
    tables["F1 transfer"] = transfer
    tables["Runtime summary"] = timings
    atomic_write_csv(transfer, cfg.root / "filter_f1_transfer_metrics.csv")
    atomic_write_csv(timings, cfg.root / "filter_f2_runtime_summary.csv")
    atomic_write_csv(acceptance, cfg.root / "filter_acceptance.csv")
    with NamedTemporaryFile(dir=cfg.root, suffix=".xlsx") as temp:
        with pd.ExcelWriter(temp.name, engine="openpyxl") as excel:
            acceptance.to_excel(excel, sheet_name="Acceptance", index=False)
            for name, table in tables.items():
                table.to_excel(excel, sheet_name=name, index=False)
            from openpyxl.styles import Font, PatternFill
            from openpyxl.utils import get_column_letter

            for sheet in excel.book.worksheets:
                sheet.freeze_panes = "A2"
                sheet.auto_filter.ref = sheet.dimensions
                for header in sheet[1]:
                    header.fill = PatternFill("solid", fgColor="233C51")
                    header.font = Font(name="Calibri", bold=True, color="FFFFFF")
                    values = (
                        sheet.cell(i, header.column).value
                        for i in range(2, min(90, sheet.max_row) + 1)
                    )
                    width = max(
                        [len(str(header.value)) + 2]
                        + [len(str(v)) + 1 for v in values if isinstance(v, str)]
                    )
                    sheet.column_dimensions[get_column_letter(header.column)].width = min(
                        48, max(11, width)
                    )
        import shutil

        shutil.copyfile(temp.name, cfg.root / "filter_benchmark_summary.xlsx")
    counts = pd.read_csv(cfg.root / "manifest" / "external_inputs.csv").stage.value_counts()
    (cfg.root / "RESULTS.md").write_text(results_text(acceptance, f2, f4, f3, transfer, counts))
    archive_replay(cfg)
    print(acceptance.to_string(index=False), flush=True)
    print(f"Holm-supported F2 contrasts: {f2.on_superior.sum()}/{f2.primary.sum()}", flush=True)


def archive_replay(cfg):
    """Record the exact local, including uncommitted, benchmark sources used for replay."""
    import shutil
    import platform
    from dataclasses import asdict
    import scipy
    import numpy
    from .filter_f2 import MODELS, notch_model
    from .sync_config import trash_existing_paths

    source = Path(__file__).resolve().parents[3]
    archive = cfg.root / "manifest" / "replay"
    archive.mkdir(parents=True, exist_ok=True)
    files = [
        *sorted((source / "paper/pd/validation").glob("filter_*.py")),
        *[
            source / "src/lfptensorpipe/ground_truth" / n
            for n in ("base_lfp.py", "filter.py", "common.py")
        ],
        *[
            source / "src/lfptensorpipe/preproc" / n
            for n in (
                "filter.py",
                "notch.py",
                "cleanline.py",
                "cleanline_adaptive.py",
                "removepli.py",
            )
        ],
        source / "paper/pd/validation/sync_config.py",
        source / "paper/pd/viz/visualpaper.py",
        source / "paper/pd/viz/defaults.py",
        source / "paper/pd/configs/viz/filter_validation.yaml",
        source / "paper/pd/validation/matlab/run_filter_references.m",
    ]
    for path in [*files, cfg.config_path]:
        relative = path.relative_to(source) if path.is_relative_to(source) else Path(path.name)
        target = archive / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and path.read_bytes() == target.read_bytes():
            continue
        trash_existing_paths([target])
        shutil.copy2(path, target)
    import subprocess

    checkout = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    actual = pd.read_csv(
        cfg.root / "manifest" / "external_outputs.csv", usecols=["matlab"], nrows=1
    )
    params = dict(
        repository_commit=checkout,
        matlab=actual.matlab.iloc[0],
        python=platform.python_version(),
        numpy=numpy.__version__,
        scipy=scipy.__version__,
        mne=mne.__version__,
        system=platform.platform(),
        base_lfp=asdict(cfg.base),
        model_parameters={m: notch_model(m)["params_by_method"][m] for m in MODELS},
        ft_dft_neighbour=dict(dftbandwidth=[1, 2, 3], dftneighbourwidth=[2, 2, 2]),
        participants="Synthetic inputs only",
        fif_format="double",
        mat_data="double",
    )
    from .filter_io import write_manifest

    write_manifest(archive / "execution_settings.json", json.dumps(params, indent=2) + "\n", True)


def run_scores(cfg, stage, workers, overwrite):
    manifest = cfg.root / "manifest"
    inputs = input_manifest(cfg)
    refs = json.loads((manifest / "external_config.json").read_text())
    stages = list(FILES) if stage == "all" else [stage]
    for name in stages:
        receipt = manifest / f"{name}_score.json"
        paths = [cfg.root / file for file in FILES[name]]
        expected = stage_key(cfg, name, inputs, refs)
        if (
            receipt.is_file()
            and json.loads(receipt.read_text()) == expected
            and all(p.is_file() for p in paths)
            and not overwrite
        ):
            print(f"Reusing completed {name}", flush=True)
            continue
        guard_planned_outputs(paths + [receipt], overwrite=overwrite)
        if name == "f2":
            score_f2(cfg, workers, overwrite)
        else:
            {"f1": score_f1, "f3": score_f3, "f4": score_f4}[name](cfg)
        receipt.write_text(json.dumps(expected, indent=2) + "\n")
        print(f"Completed {name}", flush=True)
    if stage == "all":
        aggregate_files = [
            cfg.root / "filter_acceptance.csv",
            cfg.root / "filter_benchmark_summary.xlsx",
            cfg.root / "filter_f1_transfer_metrics.csv",
            cfg.root / "filter_f2_runtime_summary.csv",
            cfg.root / "RESULTS.md",
            manifest / "outputs.csv",
            manifest / "summary_inputs.json",
        ]
        stamps = {name: (manifest / f"{name}_score.json").stat().st_mtime_ns for name in FILES}
        if (
            all(p.is_file() for p in aggregate_files)
            and json.loads(aggregate_files[-1].read_text()) == stamps
            and not overwrite
        ):
            print("Reusing completed summary", flush=True)
            return
        guard_planned_outputs(aggregate_files, overwrite=overwrite)
        summarize(cfg)
        rows = [{"stage": k, "artifact": f} for k, files in FILES.items() for f in files]
        rows += [
            {"stage": "all", "artifact": f}
            for f in (
                "filter_benchmark_summary.xlsx",
                "filter_acceptance.csv",
                "filter_f1_transfer_metrics.csv",
                "filter_f2_runtime_summary.csv",
                "RESULTS.md",
            )
        ]
        atomic_write_csv(pd.DataFrame(rows), manifest / "outputs.csv")
        aggregate_files[-1].write_text(json.dumps(stamps, indent=2) + "\n")
