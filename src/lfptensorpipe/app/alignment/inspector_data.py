"""Read the accepted Align Run geometry, warped metrics and native signal on demand."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from lfptensorpipe.app.alignment.generation import (
    accepted_alignment_artifact_paths,
    alignment_generation_rerun_message,
    latest_alignment_step_entry,
)
from lfptensorpipe.app.alignment.paths import alignment_warp_labels_path
from lfptensorpipe.app.alignment.warper_builder import _resolve_target_duration_s
from lfptensorpipe.app.preproc_service import preproc_step_raw_path
from lfptensorpipe.io.pkl_io import load_pkl
from lfptensorpipe.lfp.mask.annotations import annotation_sample_support_by_channel
from lfptensorpipe.lfp.burst.timeline import WarpSegment, build_warp_segments
from lfptensorpipe.lfp.warp.event_anchored_linear import cue_response_anchors
from lfptensorpipe.utils.transforms import (
    VALUE_TRANSFORM_POLICY_KEY,
    TransformPolicy,
    transform_policy_from_metadata,
)

from .inspector_config import SIGNAL
from .trial_config import epoch_time_axes


def runs(mask):
    """Contiguous half-open slices of a one-dimensional Boolean mask."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


@dataclass
class SignalSpan:
    time: np.ndarray
    end: np.ndarray
    values: np.ndarray
    seconds_per_unit: float
    segment: WarpSegment
    boundaries: tuple = ()
    sample_time: np.ndarray | None = None
    sample_end: np.ndarray | None = None


@dataclass
class MetricGrid:
    values: np.ndarray
    channels: list[str]
    freq: np.ndarray
    time: np.ndarray
    notches: list
    bands: dict
    transform_policy: TransformPolicy | None = None

    @property
    def numeric(self):
        return np.issubdtype(self.freq.dtype, np.number)

    def frequency_mask(self, selection):
        mask = np.ones(len(self.freq), dtype=bool)
        if self.numeric:
            for lo, hi in self.notches:
                mask &= (self.freq < lo) | (self.freq > hi)
        if selection == "All":
            return mask
        if self.numeric and "hz" in selection:
            lo, hi = selection["hz"]
            return mask & (self.freq >= lo) & (self.freq <= hi)
        if not self.numeric and "label" in selection:
            if "segments_hz" in selection and selection[
                "segments_hz"
            ] != self.bands.get(selection["label"]):
                return np.zeros_like(mask)
            return mask & (self.freq.astype(str) == selection["label"])
        return np.zeros(len(self.freq), dtype=bool)


class InspectorData:
    def __init__(self, resolver, slug):
        self.resolver = resolver
        self.slug = slug
        self.paths = dict(
            accepted_alignment_artifact_paths(resolver, trial_slug=slug, stage="run")
        )
        if not self.paths:
            raise ValueError(
                alignment_generation_rerun_message(
                    resolver, trial_slug=slug, stage="run"
                )
                or "Run Align Epochs with the current trial settings first."
            )
        self.run_index, entry = latest_alignment_step_entry(
            resolver, trial_slug=slug, step="run_align_epochs"
        )
        self.method = entry["params"]["method"]
        self.params = entry["params"]["method_params"]
        labels = load_pkl(alignment_warp_labels_path(resolver, slug))
        self.epochs = labels["ALL"]
        self.raw_path = preproc_step_raw_path(resolver, "finish")
        self.metrics = ([SIGNAL] if self.raw_path.is_file() else []) + list(self.paths)
        self.axis = "percent"
        self.bounds = (0.0, 100.0)
        params = self.params
        self.pre_cue_s = params.get("cue_response", {}).get("pre_cue_s")
        if self.pre_cue_s is not None:
            params = {
                **params,
                "linear_warp": True,
                "anchors_percent": cue_response_anchors(params["cue_response"]),
            }
        if self.pre_cue_s is not None or self.method in ("pad_warper", "concat_warper"):
            self.axis = "epoch_seconds"
            self.bounds = (
                0.0,
                _resolve_target_duration_s(
                    method=self.method, method_params=params, epochs_by_label=labels
                ),
            )
        self.unit = "%" if self.axis == "percent" else "s"
        lo, hi = self.bounds
        self.mappings = []
        for epoch in self.epochs:
            segments = build_warp_segments(self.method, params, epoch)
            self.mappings.append(
                [
                    WarpSegment(
                        lo + s.target_start * (hi - lo) / 100,
                        lo + s.target_end * (hi - lo) / 100,
                        s.source_start,
                        s.source_end,
                        s.occurrence,
                    )
                    for s in segments
                ]
            )
        self._grid = None
        self._metric = None

    @cached_property
    def signal_channels(self):
        import mne

        with mne.io.read_raw_fif(self.raw_path, preload=False, verbose="ERROR") as raw:
            return list(raw.ch_names)

    def channels(self, metric):
        return self.signal_channels if metric == SIGNAL else self.grid(metric).channels

    def grid(self, metric):
        if self._metric == metric:
            return self._grid
        if metric not in self.paths:
            raise ValueError(f"Metric unavailable in this Run: {metric}")
        payload = load_pkl(self.paths[metric])
        meta = payload["meta"]
        axes = epoch_time_axes(meta["axes"])
        source = meta.get("source") or {}
        src = source.get("params", {})
        freq = np.asarray(axes["freq"])
        self._grid = MetricGrid(
            np.asarray(payload["tensor"], dtype=float),
            [str(c) for c in axes["channel"]],
            freq,
            np.asarray(
                axes["percent" if self.axis == "percent" else "time"], dtype=float
            ),
            source.get("notch_intervals_hz", src.get("notch_intervals_hz", [])),
            src.get("bands_segments_hz", {}),
            (
                transform_policy_from_metadata(meta)
                if VALUE_TRANSFORM_POLICY_KEY in meta
                else None
            ),
        )
        self._metric = metric
        return self._grid

    def validate_rule(self, rule):
        metric = rule["metric"]
        if metric not in self.metrics:
            raise ValueError(f"Metric unavailable in this trial: {metric}")
        if "axis" in rule and rule["axis"] != self.axis:
            raise ValueError(
                f"Review the time settings: {rule['axis']} differs from {self.axis}."
            )
        channels = rule["channels"]
        if channels != "All":
            missing = set(channels) - set(self.channels(metric))
            if missing:
                raise ValueError(
                    "Channels unavailable in this trial: " + ", ".join(sorted(missing))
                )
        if (
            rule["frequency"] != "All"
            and not self.grid(metric).frequency_mask(rule["frequency"]).any()
        ):
            raise ValueError("The selected frequency range or bin is unavailable.")

    def read_signal(self, indices=None):
        """Read only the source fragments of the requested epochs, with scoped BAD/EDGE masks."""
        import mne

        result = []
        with mne.io.read_raw_fif(self.raw_path, preload=False, verbose="ERROR") as raw:
            sf = float(raw.info["sfreq"])
            invalid, boundaries, _ = annotation_sample_support_by_channel(
                raw, channels=raw.ch_names, keep=("bad", "edge")
            )
            for name in raw.info["bads"]:
                invalid[raw.ch_names.index(name)] = True
            for index in range(len(self.epochs)) if indices is None else indices:
                spans = []
                for part, s in enumerate(self.mappings[index]):
                    start = int(
                        np.clip(np.floor(s.source_start * sf + 1e-9), 0, raw.n_times)
                    )
                    stop = int(
                        np.clip(np.ceil(s.source_end * sf - 1e-9), 0, raw.n_times)
                    )
                    include_endpoint = (
                        self.method == "linear_warper"
                        and self.axis == "percent"
                        and part == len(self.mappings[index]) - 1
                        and stop < raw.n_times
                        and abs(stop / sf - s.source_end) < 1e-10
                    )
                    if include_endpoint:
                        stop += 1
                    sample_indices = np.arange(start, stop)
                    times = sample_indices / sf
                    source_bounds = (s.source_start, s.source_end)
                    target_bounds = (s.target_start, s.target_end)
                    cell_start = np.interp(times, source_bounds, target_bounds)
                    cell_end = np.interp(times + 1 / sf, source_bounds, target_bounds)
                    if include_endpoint:
                        cell_start[-1] = cell_end[-1] = s.target_end
                    values = (
                        raw.get_data(start=start, stop=stop) * 1e6
                        if stop > start
                        else np.empty((len(raw.ch_names), 0))
                    )
                    values[invalid[:, start:stop]] = np.nan
                    values[~np.isfinite(values)] = np.nan
                    scale = (s.source_end - s.source_start) / (
                        s.target_end - s.target_start
                    )
                    sample_end = None
                    if self.method == "stack_warper":
                        first = max(0, round(s.source_start * sf))
                        last = min(raw.n_times, round(s.source_end * sf)) - 1
                        sample_time = s.target_start + (sample_indices - first) * (
                            s.target_end - s.target_start
                        ) / max(1, last - first)
                        sample_time[
                            (sample_indices < first) | (sample_indices > last)
                        ] = np.nan
                        if last > first:
                            sample_time[sample_indices == last] = s.target_end
                        sample_end = np.minimum(
                            s.target_end,
                            sample_time
                            + (s.target_end - s.target_start) / max(1, last - first),
                        )
                    else:
                        # Reading starts at the overlapping cell for coverage. Its
                        # waveform center belongs to exactly one adjoining segment.
                        first = int(np.ceil(s.source_start * sf - 1e-9))
                        sample_time = cell_start.copy()
                        sample_time[sample_indices < first] = np.nan
                    cuts = tuple(
                        tuple(
                            p - start
                            for p in points
                            if start <= p < stop and np.isfinite(sample_time[p - start])
                        )
                        for points in boundaries
                    )
                    spans.append(
                        SignalSpan(
                            cell_start,
                            cell_end,
                            values,
                            scale,
                            s,
                            cuts,
                            sample_time,
                            sample_end,
                        )
                    )
                result.append(spans)
        return result

    @cached_property
    def native_burst(self):
        from lfptensorpipe.app.features.burst_native import _load_native_burst_tensor

        try:
            return _load_native_burst_tensor(self.resolver)
        except (FileNotFoundError, ValueError):
            return None

    def source_intervals(self, epoch, lo, hi):
        result = []
        for s in self.mappings[epoch]:
            a, b = max(lo, s.target_start), min(hi, s.target_end)
            if a < b or (lo == hi and s.target_start <= lo <= s.target_end):
                ratio = (s.source_end - s.source_start) / (
                    s.target_end - s.target_start
                )
                result.append(
                    [
                        s.source_start + (a - s.target_start) * ratio,
                        s.source_start + (b - s.target_start) * ratio,
                    ]
                )
        return result
