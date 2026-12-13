"""Shared spectral axes, strip style and PDF export for the paper panels."""

import matplotlib.pyplot as plt
import numpy as np

from ..viz import visualpaper as vp


DPI = 600
FREQUENCY_TICKS = (2, 5, 10, 20, 50, 95)
TOP_STRIP_STYLE = {
    "label_fontsize": 7,
    "label_top_bg_color": "#D7E3E0",
    "label_fontweight": "bold",
    "strip_top_height_mm": 4.5,
    "strip_pad_mm": 2.0,
}


def _save_pdf(fig, destination, *, top_label=None):
    try:
        if top_label is not None:
            vp._add_strips_mm(
                fig, np.array([[fig.axes[0]]]), col_labels=[top_label], **TOP_STRIP_STYLE
            )
        fig.savefig(destination, dpi=DPI, bbox_inches="tight")
    finally:
        plt.close(fig)
