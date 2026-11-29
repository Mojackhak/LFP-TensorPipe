"""Shared interpolation primitives and target capabilities."""

from .freq import (
    diff_freq_grids,
    interpolate_freq_axis,
    interpolate_freq_axis_transformed,
    interpolate_tensor_with_metadata_transformed,
    interpolate_tensor_with_metadata_policy,
)
from .methods import (
    interp_ar_conditional_1d,
    interp_empirical_residual_1d,
    interp_linear_1d,
    interp_pchip_1d,
)
from .registry import METHOD_LABELS, allowed_methods, notch_method

__all__ = [
    "diff_freq_grids",
    "interpolate_freq_axis",
    "interpolate_freq_axis_transformed",
    "interpolate_tensor_with_metadata_transformed",
    "interpolate_tensor_with_metadata_policy",
    "METHOD_LABELS",
    "allowed_methods",
    "notch_method",
    "interp_ar_conditional_1d",
    "interp_empirical_residual_1d",
    "interp_linear_1d",
    "interp_pchip_1d",
]
