"""Render the twelve C1 TRGC panels in the Coherence figure layout."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .connectivity_trgc import COMPARISONS, REFERENCE_LABEL, TOOLS
from .connectivity_viz import _frequency_error, _heatmap, _seed_error, _setting_labels, _steady
from .spectral_viz import _write_truth_psd


def _limit(*arrays):
    maximum = max(np.max(np.abs(a), initial=0, where=np.isfinite(a)) for a in map(np.asarray, arrays))
    return max(0.1, float(np.ceil(maximum * 10) / 10))


def render(output: Path) -> list[Path]:
    data = output / "data"
    with np.load(data / "trgc_surfaces.npz") as archive:
        values = dict(archive)
    estimates, truth = values["estimates"], values["truth"]
    differences = np.stack((estimates[:, 0] - truth, estimates[:, 1] - truth,
                            estimates[:, 0] - estimates[:, 1]), axis=1)
    estimate_limit = _limit(estimates, truth)
    steady_limit = _limit(values["steady"], values["plateau_truth"])
    steady_ticks = np.linspace(-steady_limit, steady_limit, 5)
    difference_limit = _limit(differences)
    labels = _setting_labels(values)
    settings = dict(zip(values["setting_ids"], labels, strict=True))
    frequency = pd.read_csv(data / "trgc_seed_frequency_mae.csv")
    seed = pd.read_csv(data / "trgc_seed_mae.csv")
    for table in (frequency, seed):
        table["Setting"] = table["setting"].map(settings)
    per_seed = frequency.groupby(["setting", "comparison", "seed", "frequency_hz"])["mae"].mean()
    summary = per_seed.groupby(level=["setting", "comparison", "frequency_hz"]).agg(["mean", "sem"])
    frequency_limit = _limit(summary["mean"] + summary["sem"].fillna(0))
    seed_limit = _limit(seed["mae"])
    order = np.lexsort((values["bandwidth_products"], values["resolutions_s"]))
    methods = values["methods"]
    figures = output / "figures"
    figures.mkdir()
    paths = []

    with plt.rc_context({"pdf.fonttype": 42}):
        path = figures / "trgc_tfr_truth.pdf"
        _heatmap(path, values, truth[None, None], ["Reference"], (REFERENCE_LABEL,), estimate_limit,
                 signed=True, metric_label="TRGC")
        paths.append(path)
        path = figures / "trgc_spectrum_truth.pdf"
        _write_truth_psd(path, values["frequencies_hz"], values["plateau_truth"].T,
                         (-steady_limit, steady_limit), steady_ticks, y_label="TRGC", legend_loc="upper left")
        paths.append(path)
        for method in ("morlet", "multitaper"):
            indices = order[methods[order] == method]
            names = [labels[index] for index in indices]
            path = figures / f"trgc_tfr_estimates_{method}.pdf"
            _heatmap(path, values, estimates[indices], names, TOOLS, estimate_limit,
                     signed=True, metric_label="TRGC")
            paths.append(path)
            path = figures / f"trgc_tfr_difference_{method}.pdf"
            _heatmap(path, values, differences[indices], names, COMPARISONS, difference_limit,
                     difference=True, metric_label="TRGC")
            paths.append(path)
            path = figures / f"trgc_steady_{method}.pdf"
            _steady(path, values, indices, names, metric_label="TRGC", reference_label=REFERENCE_LABEL,
                    y_limits=(-steady_limit, steady_limit), y_ticks=steady_ticks)
            paths.append(path)
            path = figures / f"trgc_frequency_mae_{method}.pdf"
            _frequency_error(path, values, frequency[frequency["Setting"].isin(names)], names, frequency_limit,
                             method=method, comparisons=COMPARISONS, metric_label="TRGC")
            paths.append(path)
            path = figures / f"trgc_seed_mae_{method}.pdf"
            _seed_error(path, seed[seed["Setting"].isin(names)], names, seed_limit,
                        method=method, comparisons=COMPARISONS, metric_label="TRGC")
            paths.append(path)
    return paths
