"""Measured stimulation states on the BrainSense time-domain sample timeline."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from math import ceil, isfinite
from typing import Any

from lfptensorpipe.io.source_metadata import MEDTRONIC_STIM_SOURCE

from ._packets import _CLOCK_PERIOD_MS
from .brainsense import ParseError, _Run, _normalize_channel_name, _parse_iso8601_to_utc


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if isfinite(number) else None


def _clock_offset(run: _Run, stamp: datetime, tick: float, rate: float) -> float | None:
    """Locate the first telemetry reading in milliseconds from the first LFP sample."""
    wall_ms = (stamp - run.run_start_utc).total_seconds() * 1000
    offsets = set()
    for entry in run.channels.values():
        if entry.first_delivery is None:
            continue
        end_tick, samples = entry.first_delivery
        delta = tick - end_tick
        delta += round((wall_ms - delta) / _CLOCK_PERIOD_MS) * _CLOCK_PERIOD_MS
        if abs(delta - wall_ms) > 1000:
            return None
        offsets.add(delta + (samples - 1) * 1000 / rate)
    return offsets.pop() if len(offsets) == 1 else None


def _read_intervals(
    power: dict[str, Any], run: _Run, stamp: datetime, lfp_rate: float
) -> list[tuple[float, float, tuple[float | None, float | None]]]:
    rate = _number(power.get("SampleRateInHz"))
    readings = power.get("LfpData")
    if rate is None or rate <= 0 or not isinstance(readings, list) or not readings:
        return []
    if not isinstance(readings[0], dict):
        return []
    first = _number(readings[0].get("TicksInMs"))
    if first is None:
        return []
    time_ms = _clock_offset(run, stamp, first, lfp_rate)
    if time_ms is None:
        return []

    period_ms = 1000 / rate
    end_ms = run.n_times * 1000 / lfp_rate
    previous = first
    samples = []
    for index, row in enumerate(readings):
        if not isinstance(row, dict):
            continue
        tick = first if index == 0 else _number(row.get("TicksInMs"))
        if tick is None:
            continue
        delta = tick - previous
        if delta < 0:
            delta += _CLOCK_PERIOD_MS
            if not 0 < delta < _CLOCK_PERIOD_MS / 2:
                return []
        if index and delta == 0:
            return []
        time_ms += delta
        previous = tick
        left, right = row.get("Left"), row.get("Right")
        state = (
            _number(left.get("mA")) if isinstance(left, dict) else None,
            _number(right.get("mA")) if isinstance(right, dict) else None,
        )
        samples.append((time_ms, state))

    intervals: list[tuple[float, float, tuple[float | None, float | None]]] = []
    for i, (at, state) in enumerate(samples):
        next_at = samples[i + 1][0] if i + 1 < len(samples) else end_ms
        start, stop = max(0.0, at), min(at + period_ms, next_at, end_ms)
        if start >= stop or state == (None, None):
            continue
        if intervals and intervals[-1][1] == start and intervals[-1][2] == state:
            start = intervals.pop()[0]
        intervals.append((start, stop, state))
    return intervals


def _settings(snapshot: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {}
    if not isinstance(snapshot, dict):
        return settings
    if isinstance(snapshot.get("ActiveGroup"), str):
        settings["active_group"] = snapshot["ActiveGroup"]
    for side in ("Left", "Right"):
        config = snapshot.get(side)
        if not isinstance(config, dict):
            continue
        prefix = side.lower()
        settings[prefix + "_frequency_hz"] = _number(config.get("RateInHertz"))
        settings[prefix + "_pulse_width_us"] = _number(
            config.get("PulseWidthInMicroSecond")
        )
        contacts = []
        electrodes = config.get("ElectrodeState")
        if isinstance(electrodes, list):
            for e in electrodes:
                if not isinstance(e, dict):
                    continue
                electrode, polarity = e.get("Electrode"), e.get("ElectrodeStateResult")
                if isinstance(electrode, str) and isinstance(polarity, str):
                    contacts.append(
                        f"{electrode.split('.')[-1]} {polarity.split('.')[-1]}"
                    )
        if contacts:
            settings[prefix + "_contacts"] = ", ".join(contacts)
    return settings


def _value(value: float | None) -> str:
    return "?" if value is None else str(value).removesuffix(".0")


def _label(left: float | None, right: float | None, settings: dict[str, Any]) -> str:
    parts = ["DBS_STIM", f"L {_value(left)} mA", f"R {_value(right)} mA"]
    for key, unit in (("frequency_hz", "Hz"), ("pulse_width_us", "µs")):
        lval, rval = settings.get("left_" + key), settings.get("right_" + key)
        if lval == rval:
            parts.append(f"{_value(lval)} {unit}")
        else:
            parts.append(f"L {_value(lval)} / R {_value(rval)} {unit}")
    return " | ".join(parts)


def append_stimulation(
    raw: Any, power_records: Any, runs: list[_Run], *, version: str
) -> None:
    """Attach observed states only for unambiguous time/channel matches."""
    if not isinstance(power_records, list):
        return
    matches = defaultdict(list)
    for power in power_records:
        if not isinstance(power, dict) or not isinstance(power.get("Channel"), str):
            continue
        try:
            channels = {
                _normalize_channel_name(s, version=version)
                for s in power["Channel"].split(",")
            }
            stamp = _parse_iso8601_to_utc(
                power.get("FirstPacketDateTime"),
                version=version,
                field="FirstPacketDateTime",
            )
        except ParseError:
            continue
        candidates = [
            i
            for i, run in enumerate(runs)
            if channels == run.channels.keys()
            and abs((stamp - run.run_start_utc).total_seconds()) <= 1
        ]
        for i in candidates:
            matches[i].append((power, stamp, len(candidates)))

    annotations = []
    rate = raw.info["sfreq"]
    for i, run in enumerate(runs):
        paired = matches.get(i, [])
        if len(paired) != 1 or paired[0][2] != 1:
            continue
        power, stamp, _ = paired[0]
        settings = _settings(power.get("TherapySnapshot"))
        for start_ms, stop_ms, (left, right) in _read_intervals(
            power, run, stamp, rate
        ):
            start = ceil(start_ms * rate / 1000)
            stop = min(run.n_times, ceil(stop_ms * rate / 1000))
            if start >= stop:
                continue
            extra = {
                **settings,
                "source": MEDTRONIC_STIM_SOURCE,
                "recording_number": i + 1,
                "recording_start_utc": run.run_start_utc.isoformat().replace(
                    "+00:00", "Z"
                ),
                "telemetry_onset_s": start_ms / 1000,
                "telemetry_end_s": stop_ms / 1000,
                "left_ma": left,
                "right_ma": right,
            }
            annotations.append(
                (
                    (run.start_sample + start) / rate,
                    (stop - start) / rate,
                    _label(left, right, settings),
                    extra,
                )
            )
    if annotations:
        import mne

        onsets, durations, labels, extras = zip(*annotations)
        raw.set_annotations(
            raw.annotations
            + mne.Annotations(
                onsets,
                durations,
                list(labels),
                extras=list(extras),
                orig_time=raw.info["meas_date"],
            )
        )
