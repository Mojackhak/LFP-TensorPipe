"""Inputs and method configurations for the approved ECG experiment."""

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parents[1] / "configs/validation/ecg_benchmark.yaml"


@dataclass(frozen=True)
class EcgConfig:
    output_root: Path
    seed: int
    replicates: list[int]
    sfreq: float
    duration: float
    channels: list[str]
    amplitudes_uv: dict[str, list[int]]
    wide_epoch_ms: list[float]
    match_ms: float
    bandwidth_hz: float
    beta_limit_db: float

    @classmethod
    def load(cls, path=DEFAULT):
        data = yaml.safe_load(Path(path).read_text())
        data["output_root"] = Path(data["output_root"])
        config = cls(**data)
        if (
            len(set(config.replicates)) != len(config.replicates)
            or not config.replicates
        ):
            raise ValueError("Replicates must be unique and nonempty.")
        return config

    def methods(self, scenario):
        methods = {} if scenario == "E4" else {"none": ("none", {})}
        methods.update({m: (m, {}) for m in ("template", "svd", "perceive")})
        if scenario == "E3":
            pre, post = self.wide_epoch_ms
            for m in ("template", "svd"):
                for flag, suffix in ((False, "wide_qrs"), (True, "wide_pqrst")):
                    methods[f"{m}_{suffix}"] = (
                        m,
                        {"pre_ms": pre, "post_ms": post, "pqrst": flag},
                    )
        return methods
