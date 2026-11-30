"""Pure synthetic and semi-synthetic ground-truth generators for LFP-TensorPipe."""

from .common import build_fieldtrip_raw_struct, derive_rng, derive_seed, export_gt_bundle
from .sync import (
    DEFAULT_MEDTRONIC_STIM_SOURCE,
    SyncAnalyticSpec,
    SyncE2ECase,
    SyncEstimatorComparisonGT,
    SyncHeatmapGridGT,
    SyncHeatmapScenario,
    build_cell_marker_arrays,
    build_sync_analytic_spec,
    generate_sync_contract_fixtures,
    generate_sync_e2e_case,
    generate_sync_estimator_comparison_gt,
    generate_sync_heatmap_gt,
    save_sync_estimator_comparison_gt_archive,
    save_sync_heatmap_gt_archive,
    write_external_sync_files,
)

__all__ = [
    "DEFAULT_MEDTRONIC_STIM_SOURCE",
    "SyncAnalyticSpec",
    "SyncE2ECase",
    "SyncEstimatorComparisonGT",
    "SyncHeatmapGridGT",
    "SyncHeatmapScenario",
    "build_cell_marker_arrays",
    "build_fieldtrip_raw_struct",
    "build_sync_analytic_spec",
    "derive_rng",
    "derive_seed",
    "export_gt_bundle",
    "generate_sync_contract_fixtures",
    "generate_sync_e2e_case",
    "generate_sync_estimator_comparison_gt",
    "generate_sync_heatmap_gt",
    "save_sync_estimator_comparison_gt_archive",
    "save_sync_heatmap_gt_archive",
    "write_external_sync_files",
]
