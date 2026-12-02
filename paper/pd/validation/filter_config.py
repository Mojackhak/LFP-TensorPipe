"""Read the paper Filter benchmark specification and enumerate its input cells."""

from dataclasses import dataclass
from pathlib import Path
import yaml
from lfptensorpipe.ground_truth.base_lfp import BaseLfpSpec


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
    external: dict
    config_path: Path


def load_config(path):
    obj = yaml.safe_load(Path(path).read_text())
    shape = obj["base_shape"]
    base = BaseLfpSpec(
        sfreq=float(obj["sampling_rate_hz"]),
        channels=int(obj["channels"]),
        rms_uv=float(obj["base_rms_uv"]),
        exponent=float(shape["exponent"]),
        peaks=tuple(tuple(map(float, peak)) for peak in shape["peaks"]),
        calibration_hz=tuple(map(float, shape["calibration_hz"])),
        minimum_hz=float(shape["minimum_hz"]),
    )
    cfg = FilterConfig(
        Path(obj["output_root"]),
        int(obj["seed"]),
        base,
        int(obj["replicates"]),
        tuple(map(int, obj["durations_s"])),
        obj["f1"],
        obj["f2"],
        obj["f3"],
        obj["f4"],
        obj["external"],
        Path(path).resolve(),
    )
    if (
        cfg.base.sfreq != 500
        or cfg.replicates < 1
        or not set(cfg.f2["primary"]) <= set(cfg.f2["scenarios"])
    ):
        raise ValueError("Invalid sample rate, replicate count or primary Filter scenarios")
    return cfg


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
                "f3", f"f3_{scope}_{artifact}", cfg.f3["duration_s"], scenario=artifact, scope=scope
            )
    for n in cfg.f4["channels"]:
        yield entry("f4", f"f4_{n}ch", cfg.f4["duration_s"], channels=n)
