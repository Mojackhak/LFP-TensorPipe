"""Canonical interpolation choices at each reconstruction boundary."""

from __future__ import annotations

METHOD_LABELS = {
    "none": "None",
    "linear": "Linear",
    "pchip": "PCHIP",
    "empirical_residual": "Empirical residual",
    "ar_conditional": "AR conditional",
    "coherency_unwrap": "Coherency unwrap",
}

# Hover text for choices whose names do not explain themselves.
METHOD_TOOLTIPS = {
    "pchip": "Shape-preserving piecewise cubic curve through the neighboring values.",
    "empirical_residual": (
        "Adds the residual shape of a clean, equal-width neighboring segment "
        "to the line between the endpoints."
    ),
    "ar_conditional": (
        "Samples a bridge from an autoregressive model fitted to equal clean "
        "flanks on both sides."
    ),
    "coherency_unwrap": (
        "Rebuilds the CSD from Fisher-z coherency magnitude and locally "
        "unwrapped phase."
    ),
}

_SCALAR = ("linear", "pchip")
_METHODS = {
    "gaps": (*_SCALAR, "empirical_residual", "ar_conditional"),
    "peaks": _SCALAR,
    "raw_power": _SCALAR,
    "periodic_aperiodic": ("empirical_residual", "linear", "pchip", "ar_conditional"),
    **{
        key: _SCALAR
        for key in ("coherence", "imcoh_abs", "plv", "ciplv", "pli", "wpli")
    },
    "trgc": ("linear", "pchip", "coherency_unwrap"),
    "psi": ("none",),
    "burst": ("none",),
}


def allowed_methods(target: str, estimator: str | None = None) -> tuple[str, ...]:
    if target == "burst" and estimator in ("morlet", "multitaper"):
        return ("none", "linear", "pchip")
    return _METHODS[target]


def notch_method(target: str, params: dict) -> str:
    """Normalize a missing setting to the legacy default and validate explicit values."""
    allowed = allowed_methods(target, params.get("method"))
    value = params.get("notch_interp_method", allowed[0])
    if value not in allowed:
        raise ValueError(
            f"{target}.notch_interp_method must be one of {', '.join(allowed)}."
        )
    return value
