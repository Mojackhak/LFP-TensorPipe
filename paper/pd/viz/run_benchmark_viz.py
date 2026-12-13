"""Unified Python Spec CLI for active streamlined benchmark publication figures.

Mirrors ``paper.pd.viz.run_viz`` using declarative Python specs over the shared
``visualpaper.py`` + ``defaults.py`` style layer, enabling selective regeneration
of individual benchmark figures or sections without triggering unrelated renders.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from paper.pd.validation import (
    clinical_build_tensor_viz as clinical_viz,
    reref_viz,
    sync_viz,
    synthetic_build_tensor_overview_viz as synth_viz,
)

DEFAULT_BENCHMARKS_ROOT = synth_viz.DEFAULT_BENCHMARKS_ROOT
BENCHMARK_SECTIONS: tuple[str, ...] = (
    "sync",
    "synthetic_overview",
    "reref",
    "clinical_overview",
)


@dataclass(frozen=True)
class BenchmarkVizSpec:
    name: str
    section: str
    description: str
    outputs: tuple[str, ...]
    runner: Callable[[Path], list[Path]]


def _synth_out(root: Path) -> Path:
    return root / "build_tensor" / "synthetic_overview" / "figures"


def _f3_out(root: Path) -> Path:
    return root / "filter_validation" / "diagnostics" / "f3_boundary"


def _reref_root(root: Path) -> Path:
    return root / "rereference"


def _clinical_root(root: Path) -> Path:
    return root / "build_tensor" / "clinical"


def _run_supp_s5_all6(root: Path) -> list[Path]:
    df_mae = synth_viz._load_all10_seed_mae(root / "build_tensor")
    return [
        synth_viz.render_supp_s5_all6_settings(
            df_mae, _synth_out(root) / "synthetic_overview_mae_all6_settings.pdf"
        )
    ]


def _run_supp_s5_steady_mt5s_remaining6(root: Path) -> list[Path]:
    return [
        synth_viz.render_supp_s5_steady_mt5s_p6_remaining6(
            root / "build_tensor",
            _synth_out(root) / "synthetic_overview_steady_mt5s_p6_remaining6.pdf",
        )
    ]


def _run_supp_s6_steady(root: Path) -> list[Path]:
    return [
        synth_viz.render_supp_s6_steady(
            root / "build_tensor",
            "morlet_0.3s",
            _synth_out(root) / "synthetic_overview_steady_morlet_0p3s.pdf",
        )
    ]


def _run_supp_s6_freq_mae(root: Path) -> list[Path]:
    df_freq, df_psi_band = synth_viz._load_all10_freq_mae(root / "build_tensor")
    return [
        synth_viz.render_supp_s6_frequency_mae(
            df_freq,
            df_psi_band,
            _synth_out(root) / "synthetic_overview_frequency_mae_canonical.pdf",
        )
    ]


def _run_supp_s7_specparam(root: Path) -> list[Path]:
    return synth_viz.render_supp_s7_specparam(root / "build_tensor", _synth_out(root))


def _run_supp_s8_specparam_smoothing(root: Path) -> list[Path]:
    return synth_viz.render_supp_s8_specparam_smoothing(
        root / "build_tensor", _synth_out(root)
    )


def _run_supp_s9_masking(root: Path) -> list[Path]:
    return [
        synth_viz.render_supp_s9_masking_summary(
            root / "build_tensor",
            _synth_out(root) / "synthetic_overview_masking_summary.pdf",
        )
    ]


def _run_supp_s3_filter_f3(root: Path) -> list[Path]:
    return [
        synth_viz.render_filter_f3_full(
            root, _f3_out(root) / "filter_f3_boundary_isolation.pdf"
        )
    ]


def _run_fig5_filter_f3_compact(root: Path) -> list[Path]:
    return [
        synth_viz.render_fig5_filter_f3_bandpass_compact(
            root, _synth_out(root) / "fig5_filter_f3_compact.pdf"
        )
    ]


def _run_fig5_fir_notch_compact(root: Path) -> list[Path]:
    return [
        synth_viz.render_fig5_fir_notch_compact(
            root, _synth_out(root) / "fig5_fir_notch_compact.pdf"
        )
    ]


def _run_fig5_panels(root: Path) -> list[Path]:
    return [
        synth_viz.render_fig5_representative_curves(
            root / "build_tensor", _synth_out(root) / "fig5_representative_curves.pdf"
        )
    ]


def _run_clinical_overview(setting_id: str) -> Callable[[Path], list[Path]]:
    def _runner(root: Path) -> list[Path]:
        return clinical_viz.render(_clinical_root(root), setting_id=setting_id)

    return _runner


def _run_sync_peaks(root: Path) -> list[Path]:
    paths = sync_viz.render_dual_beta_sync_panels(root / "sync_validation")
    return [Path(paths["psd_pdf"]), Path(paths["shift_pdf"])]


BENCHMARK_VIZ_SPECS: dict[str, BenchmarkVizSpec] = {
    "supp_s9_sync_drift": BenchmarkVizSpec(
        name="supp_s9_sync_drift",
        section="sync",
        description="Figure S9A: residual timing error by duration and drift",
        outputs=("sync_validation/figures/validation-sync-validation_figure-drift_heatmap_main.pdf",),
        runner=lambda root: [sync_viz.render_sync_drift_panel(root / "sync_validation")],
    ),
    "supp_s9_sync_peaks": BenchmarkVizSpec(
        name="supp_s9_sync_peaks",
        section="sync",
        description="Figure S9B–C: dual-beta spectra and peak frequency errors",
        outputs=(
            "sync_validation/figures/validation-sync-validation_figure-dual_beta_psd.pdf",
            "sync_validation/figures/validation-sync-validation_figure-dual_beta_peak_shift.pdf",
        ),
        runner=_run_sync_peaks,
    ),
    "supp_s5_mae_all6": BenchmarkVizSpec(
        name="supp_s5_mae_all6",
        section="synthetic_overview",
        description="Figure 5E: 10-metric synthetic MAE across six kernel settings",
        outputs=("build_tensor/synthetic_overview/figures/synthetic_overview_mae_all6_settings.pdf",),
        runner=_run_supp_s5_all6,
    ),
    "supp_s5_steady_mt5s_remaining6": BenchmarkVizSpec(
        name="supp_s5_steady_mt5s_remaining6",
        section="synthetic_overview",
        description="Figure S13A: Six steady-state metrics (multitaper 5 s, P=6)",
        outputs=("build_tensor/synthetic_overview/figures/synthetic_overview_steady_mt5s_p6_remaining6.pdf",),
        runner=_run_supp_s5_steady_mt5s_remaining6,
    ),
    "supp_s6_steady": BenchmarkVizSpec(
        name="supp_s6_steady",
        section="synthetic_overview",
        description="Figure S13B: Ten steady-state metrics (Morlet 0.3 s)",
        outputs=("build_tensor/synthetic_overview/figures/synthetic_overview_steady_morlet_0p3s.pdf",),
        runner=_run_supp_s6_steady,
    ),
    "supp_s6_freq_mae": BenchmarkVizSpec(
        name="supp_s6_freq_mae",
        section="synthetic_overview",
        description="Figure S14: Frequency-resolved MAE and PSI band MAE",
        outputs=("build_tensor/synthetic_overview/figures/synthetic_overview_frequency_mae_canonical.pdf",),
        runner=_run_supp_s6_freq_mae,
    ),
    "supp_s7_specparam": BenchmarkVizSpec(
        name="supp_s7_specparam",
        section="synthetic_overview",
        description="Figure S15A–B: periodic curves and aperiodic parameter MAE",
        outputs=(
            "build_tensor/synthetic_overview/figures/synthetic_overview_specparam_modes_periodic.pdf",
            "build_tensor/synthetic_overview/figures/synthetic_overview_specparam_modes_aperiodic.pdf",
        ),
        runner=_run_supp_s7_specparam,
    ),
    "supp_s8_specparam_smoothing": BenchmarkVizSpec(
        name="supp_s8_specparam_smoothing",
        section="synthetic_overview",
        description="Figure S16: SpecParam pre-fit smoothing, recovery and timing",
        outputs=(
            "build_tensor/synthetic_overview/figures/synthetic_overview_specparam_smoothing_psd.pdf",
            "build_tensor/synthetic_overview/figures/synthetic_overview_specparam_smoothing_recovery.pdf",
            "build_tensor/synthetic_overview/figures/synthetic_overview_specparam_smoothing_tradeoff.pdf",
        ),
        runner=_run_supp_s8_specparam_smoothing,
    ),
    "supp_s9_masking": BenchmarkVizSpec(
        name="supp_s9_masking",
        section="synthetic_overview",
        description="Figure S18C: Mask OFF/ON distortion for 48 tensor conditions and four pre-fit diagnostics",
        outputs=("build_tensor/synthetic_overview/figures/synthetic_overview_masking_summary.pdf",),
        runner=_run_supp_s9_masking,
    ),
    "supp_s18_masking_examples": BenchmarkVizSpec(
        name="supp_s18_masking_examples",
        section="synthetic_overview",
        description="Figure S18A–B: Masking heatmaps and Hilbert IIR boundary traces",
        outputs=(
            "build_tensor/synthetic_overview/figures/synthetic_overview_masking_heatmaps.pdf",
            "build_tensor/synthetic_overview/figures/synthetic_overview_masking_burst_iir.pdf",
        ),
        runner=lambda root: synth_viz.render_masking_examples(root / "build_tensor", _synth_out(root)),
    ),
    "supp_s3_filter_f3": BenchmarkVizSpec(
        name="supp_s3_filter_f3",
        section="synthetic_overview",
        description="Figure S11E: FIR-notch boundary isolation at 50/100/150 Hz",
        outputs=("filter_validation/diagnostics/f3_boundary/filter_f3_boundary_isolation.pdf",),
        runner=_run_supp_s3_filter_f3,
    ),
    "fig5_filter_f3_compact": BenchmarkVizSpec(
        name="fig5_filter_f3_compact",
        section="synthetic_overview",
        description="Fig. 5A: Bandpass-only 1-200 Hz FIR boundary isolation (1.65 s EDGE)",
        outputs=("build_tensor/synthetic_overview/figures/fig5_filter_f3_compact.pdf",),
        runner=_run_fig5_filter_f3_compact,
    ),
    "fig5_fir_notch_compact": BenchmarkVizSpec(
        name="fig5_fir_notch_compact",
        section="synthetic_overview",
        description="Fig. 5B: Pure FIR notch (1 Hz width, 50/100/150 Hz) time-domain and PSD comparison",
        outputs=("build_tensor/synthetic_overview/figures/fig5_fir_notch_compact.pdf",),
        runner=_run_fig5_fir_notch_compact,
    ),
    "fig5_panels": BenchmarkVizSpec(
        name="fig5_panels",
        section="synthetic_overview",
        description="Figure 5D: representative curves",
        outputs=(
            "build_tensor/synthetic_overview/figures/fig5_representative_curves.pdf",
        ),
        runner=_run_fig5_panels,
    ),
    "reref_supp_s14": BenchmarkVizSpec(
        name="reref_supp_s14",
        section="reref",
        description="Figures S25–S27: re-referencing spectra, connectivity and burst comparisons",
        outputs=(
            "rereference/figures/fig2_spectral_profiles_and_specparam.pdf",
            "rereference/figures/fig3_spectral_floor_and_agreement.pdf",
            "rereference/figures/fig4_connectivity_reference_and_zerolag.pdf",
            "rereference/figures/fig5_connectivity_spectra.pdf",
            "rereference/figures/fig6_burst_stability.pdf",
        ),
        runner=lambda root: reref_viz.render_supplementary(_reref_root(root)),
    ),
    "reref_fig6_main": BenchmarkVizSpec(
        name="reref_fig6_main",
        section="reref",
        description="Figure 6B–F: Re-referencing spectral and connectivity summaries",
        outputs=(
            "rereference/figures/fig6_reref_spectral_summary.pdf",
            "rereference/figures/fig6_reref_connectivity_summary.pdf",
        ),
        runner=lambda root: reref_viz.render_main(_reref_root(root)),
    ),
    "clinical_overview_morlet": BenchmarkVizSpec(
        name="clinical_overview_morlet",
        section="clinical_overview",
        description="Figures S21–S23, clinical cross-vendor comparisons with Morlet 0.3 s",
        outputs=(
            "build_tensor/clinical/figures/overview/clinical_overview_mae_morlet_0p3s.pdf",
            "build_tensor/clinical/figures/overview/clinical_overview_beta_agreement_morlet_0p3s.pdf",
            "build_tensor/clinical/figures/overview/clinical_overview_frequency_mae_morlet_0p3s.pdf",
        ),
        runner=_run_clinical_overview("morlet_0p3s"),
    ),
    "clinical_overview_multitaper": BenchmarkVizSpec(
        name="clinical_overview_multitaper",
        section="clinical_overview",
        description="Figures 6A, S21 and S22, clinical cross-vendor comparisons with Multitaper 5 s, P=6",
        outputs=(
            "build_tensor/clinical/figures/overview/clinical_overview_mae_multitaper_5s_p6.pdf",
            "build_tensor/clinical/figures/overview/clinical_overview_beta_agreement_multitaper_5s_p6.pdf",
            "build_tensor/clinical/figures/overview/clinical_overview_frequency_mae_multitaper_5s_p6.pdf",
        ),
        runner=_run_clinical_overview("multitaper_5s_p6"),
    ),
}


def collect_spec_names(
    *, section: str | None = None, spec_name: str | None = None
) -> list[str]:
    if spec_name is not None:
        if spec_name not in BENCHMARK_VIZ_SPECS:
            raise KeyError(f"Unknown benchmark viz spec: {spec_name!r}")
        return [spec_name]
    if section is not None:
        if section not in BENCHMARK_SECTIONS:
            raise KeyError(f"Unknown benchmark viz section: {section!r}")
        return [
            name
            for name, spec in BENCHMARK_VIZ_SPECS.items()
            if spec.section == section
        ]
    return list(BENCHMARK_VIZ_SPECS.keys())


def expected_output_paths(
    spec_names: Iterable[str],
    *,
    benchmarks_root: Path = DEFAULT_BENCHMARKS_ROOT,
) -> list[Path]:
    paths: list[Path] = []
    for name in spec_names:
        spec = BENCHMARK_VIZ_SPECS[name]
        paths.extend(benchmarks_root / rel for rel in spec.outputs)
    return paths


def run_selected_specs(
    spec_names: Iterable[str],
    *,
    benchmarks_root: Path = DEFAULT_BENCHMARKS_ROOT,
) -> list[Path]:
    rendered: list[Path] = []
    for name in spec_names:
        spec = BENCHMARK_VIZ_SPECS[name]
        rendered.extend(spec.runner(benchmarks_root))
    return rendered


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run active streamlined benchmark visualization specs. "
            "Defaults to rendering all active benchmark specs."
        )
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--section",
        choices=BENCHMARK_SECTIONS,
        help="Run all benchmark visualization specs in one section.",
    )
    group.add_argument(
        "--spec",
        choices=tuple(BENCHMARK_VIZ_SPECS.keys()),
        help="Run one explicit benchmark visualization spec.",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Run all active streamlined benchmark visualization specs (default).",
    )
    group.add_argument(
        "--list",
        action="store_true",
        help="List all configured benchmark visualization specs and exit.",
    )
    parser.add_argument(
        "--benchmarks-root",
        type=Path,
        default=DEFAULT_BENCHMARKS_ROOT,
        help=f"Benchmarks archive root. Default: {DEFAULT_BENCHMARKS_ROOT}.",
    )
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    if args.list:
        for spec in BENCHMARK_VIZ_SPECS.values():
            print(f"[{spec.section}] {spec.name} ({len(spec.outputs)} PDF): {spec.description}")
        return 0
    spec_names = collect_spec_names(section=args.section, spec_name=args.spec)
    paths = run_selected_specs(spec_names, benchmarks_root=args.benchmarks_root.resolve())
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
