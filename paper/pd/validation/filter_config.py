"""Define the Filter benchmark protocol and enumerate its input cells."""

from dataclasses import dataclass
from pathlib import Path

from lfptensorpipe.ground_truth.base_lfp import BaseLfpSpec
from lfptensorpipe.ground_truth.filter import F1_SIGNAL, F2_SIGNAL, F3_SIGNAL, F4_SIGNAL

DEFAULT_ROOT = Path("build/benchmarks/filter_validation")
CLEANLINE_REVISION = "117bffa6"
REMOVEPLI_REVISION = "9cb446a"


@dataclass(frozen=True)
class FilterConfig:
    root: Path
    seed: int
    base: BaseLfpSpec
    replicates: int
    durations: tuple
    f1: dict
    f2: dict
    f3: dict
    f4: dict


def filter_config(root: Path = DEFAULT_ROOT) -> FilterConfig:
    """Use the generator defaults and the paper's experimental design."""
    return FilterConfig(
        root=root.resolve(),
        seed=20261130,
        base=BaseLfpSpec(),
        replicates=20,
        durations=(5, 60),
        f1={**F1_SIGNAL, "duration_s": 60},
        f2={
            **F2_SIGNAL,
            "targets_hz": [50, 100, 150],
            "peak_db": 6,
            "peak_fwhm_hz": 1,
            "walk_bound_hz": 0.2,
            "walk_diffusion_hz_sqrt_s": 0.05,
            "walk_smooth_s": 0.5,
            "scenarios": [
                "stationary_10",
                "stationary_20",
                "stationary_30",
                "linear_drift",
                "random_walk",
                "am",
                "intermittent",
                "zero_line",
                "peak_lower_no_line",
                "peak_lower_with_line",
                "peak_upper_no_line",
                "peak_upper_with_line",
            ],
            "primary": [
                "stationary_20",
                "linear_drift",
                "random_walk",
                "am",
                "peak_lower_no_line",
                "peak_lower_with_line",
                "peak_upper_no_line",
                "peak_upper_with_line",
            ],
        },
        f3={
            **F3_SIGNAL,
            "duration_s": int(F3_SIGNAL["duration_s"]),
            "scopes": ["global", "ch01"],
            "artifacts": ["spike", "step", "gap"],
        },
        f4={**F4_SIGNAL, "duration_s": int(F4_SIGNAL["duration_s"]), "channels": [1, 2, 8]},
    )


def cases(cfg):
    def entry(stage, case, duration, replicate=0, scenario="", scope="", channels=None):
        return dict(
            stage=stage,
            case_id=case,
            duration=duration,
            replicate=replicate,
            scenario=scenario,
            scope=scope,
            channels=channels or cfg.base.channels,
        )

    for r in range(cfg.replicates):
        yield entry("f1", f"f1_{r:02d}", cfg.f1["duration_s"], r)
    for duration in cfg.durations:
        for scenario in cfg.f2["scenarios"]:
            if scenario == "intermittent" and duration < 60:
                continue
            for r in range(cfg.replicates):
                yield entry("f2", f"f2_{duration}_{scenario}_{r:02d}", duration, r, scenario)
    for scope in cfg.f3["scopes"]:
        for artifact in cfg.f3["artifacts"]:
            yield entry(
                "f3",
                f"f3_{scope}_{artifact}",
                cfg.f3["duration_s"],
                scenario=artifact,
                scope=scope,
            )
    for n in cfg.f4["channels"]:
        yield entry("f4", f"f4_{n}ch", cfg.f4["duration_s"], channels=n)
