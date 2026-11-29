"""Shared interpolation primitives and target capabilities."""

from .methods import (
    interp_ar_conditional_1d,
    interp_empirical_residual_1d,
    interp_linear_1d,
    interp_pchip_1d,
)
from .registry import METHOD_LABELS, allowed_methods, notch_method

__all__ = [
    "METHOD_LABELS",
    "allowed_methods",
    "notch_method",
    "interp_ar_conditional_1d",
    "interp_empirical_residual_1d",
    "interp_linear_1d",
    "interp_pchip_1d",
]
