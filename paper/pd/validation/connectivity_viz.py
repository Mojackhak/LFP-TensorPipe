"""Shared axis and legend styling for connectivity and masking panels."""

import numpy as np

COLORS = ("#E64B35", "#4DBBD5", "#00A087")
BAND_LABELS = ("Low β", "High β")
BAND_POSITIONS = np.arange(len(BAND_LABELS))


def _axis_style(ax):
    ax.tick_params(width=0.60, labelsize=6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.60)


def _framed_legend(ax, *, handles=None, loc="upper right"):
    if handles is None:
        handles, _ = ax.get_legend_handles_labels()
    legend = ax.legend(handles=handles, loc=loc, fontsize=7, framealpha=0.90,
                       facecolor="white", edgecolor="#CCCCCC", handlelength=1.2,
                       handletextpad=0.35, borderpad=0.30, labelspacing=0.35)
    legend.get_frame().set_linewidth(0.60)
    return legend
