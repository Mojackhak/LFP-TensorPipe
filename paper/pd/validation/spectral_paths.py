"""Default archive paths for the PD spectral benchmarks."""

from pathlib import Path


_BENCHMARK_ROOT = Path("/Volumes/VAL/pd/summary/benchmarks/build_tensor")
RAW_POWER_ARCHIVE = _BENCHMARK_ROOT / "raw_power"
SPECPARAM_ARCHIVE = _BENCHMARK_ROOT / "specparam"
RAW_POWER_TFR_FILENAME = "spectral_s1_tfr.npz"
