"""Connectivity backend subpackage used by the desktop app runtime."""

from .gc_csd import TRGC_NOTCH_HANDLING_SEMANTICS

CONNECTIVITY_PADDING_MODE = "automatic_kernel_support"

__all__ = ["CONNECTIVITY_PADDING_MODE", "TRGC_NOTCH_HANDLING_SEMANTICS"]
