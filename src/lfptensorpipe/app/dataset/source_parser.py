"""Source parsing and reference transform helpers for dataset imports."""

from __future__ import annotations

from datetime import timedelta
import math
from pathlib import Path
from typing import Any

from lfptensorpipe.io.source_metadata import SourceMetadata
from lfptensorpipe.io.converter import df2mne
from lfptensorpipe.io.timeline import (
    format_timeline_normalization,
    normalize_raw_timeline,
)


def _is_fif_like_path(path: Path) -> bool:
    name = str(path.name).lower()
    return name.endswith(".fif") or name.endswith(".fif.gz")


def _validate_bipolar_pairs(
    raw: Any,
    bipolar_pairs: tuple[tuple[str, str], ...],
    bipolar_names: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    names = set(str(name) for name in raw.ch_names)
    pair_names: list[str] = []
    resolved_names: list[str] = []
    if bipolar_names is not None and len(bipolar_names) != len(bipolar_pairs):
        raise ValueError("Bipolar channel names must match number of bipolar pairs.")
    for anode, cathode in bipolar_pairs:
        if anode == cathode:
            raise ValueError(f"Bipolar pair has identical channels: {anode}")
        if anode not in names:
            raise ValueError(f"Signal channel not found: {anode}")
        if cathode not in names:
            raise ValueError(f"Reference channel not found: {cathode}")
        pair_names.append(f"{anode}-{cathode}")
    for idx, pair in enumerate(bipolar_pairs):
        if bipolar_names is None:
            resolved_names.append(f"{pair[0]}-{pair[1]}")
            continue
        channel_name = str(bipolar_names[idx]).strip()
        if not channel_name:
            raise ValueError(f"Empty bipolar channel name at row {idx + 1}.")
        resolved_names.append(channel_name)
    if len(pair_names) != len(set(pair_names)):
        raise ValueError("Duplicate bipolar pairs are not allowed.")
    if len(resolved_names) != len(set(resolved_names)):
        raise ValueError("Duplicate bipolar channel names are not allowed.")
    return tuple(resolved_names)


def _apply_bipolar_reference(
    raw: Any,
    bipolar_pairs: tuple[tuple[str, str], ...],
    bipolar_names: tuple[str, ...] | None = None,
    *,
    set_bipolar_reference_fn: Any | None = None,
) -> Any:
    if not bipolar_pairs:
        return raw
    names = _validate_bipolar_pairs(raw, bipolar_pairs, bipolar_names)
    if set_bipolar_reference_fn is None:
        import mne

        set_bipolar_reference_fn = mne.set_bipolar_reference

    anodes = [pair[0] for pair in bipolar_pairs]
    cathodes = [pair[1] for pair in bipolar_pairs]
    bipolar_raw = set_bipolar_reference_fn(
        raw,
        anode=anodes,
        cathode=cathodes,
        ch_name=list(names),
        drop_refs=True,
        copy=True,
    )
    available = set(str(channel) for channel in bipolar_raw.ch_names)
    missing = [name for name in names if name not in available]
    if missing:
        raise ValueError(f"Missing bipolar channels after conversion: {missing}")
    bipolar_raw.pick_channels(list(names), ordered=True)
    mapped = _map_reference_annotations(raw, names, bipolar_pairs)
    if mapped.orig_time is None:
        mapped.onset -= raw.first_time
    bipolar_raw.set_annotations(mapped)
    return bipolar_raw


def _load_raw_from_source(
    source_path: Path,
    *,
    csv_sr: float | None,
    csv_unit: str,
) -> tuple[Any, bool]:
    suffix = source_path.suffix.lower()
    if suffix == ".csv":
        if csv_sr is None:
            raise ValueError("CSV import requires finite sr > 0.")
        csv_sr_value = float(csv_sr)
        if not math.isfinite(csv_sr_value) or csv_sr_value <= 0:
            raise ValueError("CSV import requires finite sr > 0.")
        from lfptensorpipe.io.csv.brainsense import _read_legacy_csv_table

        _, df = _read_legacy_csv_table(source_path)
        return df2mne(df, sr=csv_sr_value, unit=csv_unit), False

    import mne

    # Deliberately not normalized here: load_import_channel_names() only needs
    # ch_names, and the import runner normalizes (and reports) before saving.
    raw = mne.io.read_raw(str(source_path), preload=True, verbose="ERROR")
    return raw, _is_fif_like_path(source_path)


def parse_record_source(
    *,
    import_type: str,
    paths: dict[str, str],
    options: dict[str, Any] | None = None,
    source_metadata: SourceMetadata | None = None,
) -> tuple[Any, dict[str, str], bool]:
    """Parse one import source by selected import type.

    Every branch funnels through `normalize_raw_timeline`, so downstream steps
    (sync, reset-reference, import) always see `first_samp == 0` without any
    change to the absolute time of samples or annotations.
    """
    normalized = str(import_type).strip()
    if normalized == "Medtronic":
        from lfptensorpipe.io.medtronic import parse as parse_medtronic

        raw, report = parse_medtronic(paths, options, source_metadata=source_metadata)
        is_fif_input = False
    elif normalized == "PINS":
        from lfptensorpipe.io.pins import parse as parse_pins

        raw, report = parse_pins(paths, options, source_metadata=source_metadata)
        is_fif_input = False
    elif normalized == "Sceneray":
        from lfptensorpipe.io.sceneray import parse as parse_sceneray

        raw, report = parse_sceneray(paths, options, source_metadata=source_metadata)
        is_fif_input = False
    elif normalized == "Legacy (MNE supported)":
        from lfptensorpipe.io.mne_supported import parse as parse_mne_supported

        raw, report = parse_mne_supported(paths, options)
        is_fif_input = _is_fif_like_path(Path(str(paths.get("file_path", ""))))
    elif normalized == "Legacy (CSV)":
        from lfptensorpipe.io.csv import parse as parse_legacy_csv

        raw, report = parse_legacy_csv(paths, options)
        is_fif_input = False
    else:
        raise ValueError(f"Unsupported import type: {import_type!r}")

    raw, timeline_report = normalize_raw_timeline(raw)
    summary = format_timeline_normalization(timeline_report)
    if summary and isinstance(report, dict):
        report["timeline"] = summary
    return raw, report, is_fif_input


ResetReferenceSpec = tuple[str, str, str] | tuple[str, str, str, bool, bool]


def _unpack_reset_reference_row(
    row: Any,
    idx: int,
) -> tuple[str, str, str, bool, bool]:
    """Unpack one 3-tuple or 5-tuple reset-reference specification."""
    if len(row) == 3:
        anode_raw, cathode_raw, name_raw = row
        invert_anode_raw = False
        invert_cathode_raw = False
    elif len(row) == 5:
        anode_raw, cathode_raw, name_raw, invert_anode_raw, invert_cathode_raw = row
        if not isinstance(invert_anode_raw, bool) or not isinstance(
            invert_cathode_raw, bool
        ):
            raise ValueError(f"Invalid reset reference row at {idx}: {row!r}")
    else:
        raise ValueError(f"Invalid reset reference row at {idx}: {row!r}")
    anode = str(anode_raw).strip()
    cathode = str(cathode_raw).strip()
    name = str(name_raw).strip()
    invert_anode = invert_anode_raw if anode else False
    invert_cathode = invert_cathode_raw if cathode else False
    return anode, cathode, name, invert_anode, invert_cathode


def apply_reset_reference(
    raw: Any,
    reset_rows: tuple[ResetReferenceSpec, ...],
) -> Any:
    """Apply reset-reference rows to one raw."""
    if not reset_rows:
        return raw

    import mne
    import numpy as np

    available = set(str(ch) for ch in raw.ch_names)
    seen_names: set[str] = set()

    out_names: list[str] = []
    out_data: list[np.ndarray] = []
    out_source_channels: list[frozenset[str]] = []
    row_raws: list[Any] = []
    bipolar_row_indices: list[int] = []
    source_bads = set(str(channel) for channel in raw.info.get("bads", []))
    out_bads: list[str] = []
    metadata_template = mne.io.RawArray(
        np.zeros((len(raw.ch_names), 1), dtype=float),
        raw.info.copy(),
        verbose="ERROR",
    )

    for idx, row in enumerate(reset_rows, start=1):
        anode, cathode, name, invert_anode, invert_cathode = (
            _unpack_reset_reference_row(row, idx)
        )

        if not anode and not cathode:
            raise ValueError("A signal or reference channel is required.")
        if anode and anode not in available:
            raise ValueError(f"Signal channel not found: {anode}")
        if cathode and cathode not in available:
            raise ValueError(f"Reference channel not found: {cathode}")
        if not name:
            raise ValueError("Name is required.")
        if name in seen_names:
            raise ValueError(f"Duplicate output channel name: {name}")
        if anode and cathode and cathode == anode:
            raise ValueError("Signal channel and reference channel must be different.")

        seen_names.add(name)

        if anode and cathode:
            data_anode = raw.get_data(picks=[anode])[0]
            if invert_anode:
                data_anode = -data_anode
            data_cathode = raw.get_data(picks=[cathode])[0]
            if invert_cathode:
                data_cathode = -data_cathode
            data_out = data_anode - data_cathode
            internal_name = name
            if internal_name in available:
                internal_name = f"__lfptensorpipe_reset_reference_{idx}__"
                while internal_name in available or internal_name in seen_names:
                    internal_name = f"_{internal_name}"
            row_raw = mne.set_bipolar_reference(
                metadata_template,
                anode=anode,
                cathode=cathode,
                ch_name=internal_name,
                drop_refs=False,
                copy=True,
                on_bad="ignore",
                verbose="ERROR",
            )
            row_raw.pick([internal_name])
            if internal_name != name:
                row_raw.rename_channels({internal_name: name})
            bipolar_row_indices.append(len(row_raws))
        elif anode:
            data_anode = raw.get_data(picks=[anode])[0]
            data_out = -data_anode if invert_anode else data_anode.copy()
            row_raw = metadata_template.copy().pick([anode])
            if anode != name:
                row_raw.rename_channels({anode: name})
        else:
            data_cathode = raw.get_data(picks=[cathode])[0]
            data_out = data_cathode.copy() if invert_cathode else -data_cathode
            row_raw = metadata_template.copy().pick([cathode])
            if cathode != name:
                row_raw.rename_channels({cathode: name})

        out_names.append(name)
        out_data.append(np.asarray(data_out, dtype=float))
        out_source_channels.append(
            frozenset(channel for channel in (anode, cathode) if channel)
        )
        row_raws.append(row_raw)
        if anode in source_bads or cathode in source_bads:
            out_bads.append(name)

    mat = np.vstack(out_data)
    first_row_index = bipolar_row_indices[0] if bipolar_row_indices else 0
    merged = row_raws[first_row_index].copy()
    remaining_rows = [
        row_raw
        for row_index, row_raw in enumerate(row_raws)
        if row_index != first_row_index
    ]
    if remaining_rows:
        merged.add_channels(
            remaining_rows,
            force_update_info=bool(bipolar_row_indices),
        )
    merged.pick(out_names)
    info = merged.info.copy()
    info["bads"] = out_bads
    out = mne.io.RawArray(mat, info, verbose="ERROR")
    # `out` restarts at first_samp == 0, so onsets must be pulled back into the
    # record-relative frame or set_annotations() would crop them away.
    mapped = _map_reference_annotations(raw, out_names, out_source_channels)
    mapped.onset -= raw.first_time
    out.set_annotations(mapped)
    if raw.first_samp and raw.info["meas_date"] is not None:
        out.set_meas_date(raw.info["meas_date"] + timedelta(seconds=raw.first_time))
    return out


def _map_reference_annotations(raw, out_names, out_source_channels):
    """Retain global rows and map scoped rows to every dependent channel."""
    mapped = raw.annotations.copy()
    kept: list[int] = []
    for index, ch_names in enumerate(mapped.ch_names):
        source_scope = frozenset(str(channel) for channel in ch_names)
        if source_scope:
            output_scope = tuple(
                name
                for name, source_channels in zip(out_names, out_source_channels)
                if source_scope.intersection(source_channels)
            )
            if not output_scope:
                continue
        else:
            output_scope = ()
        kept.append(index)
        mapped.ch_names[index] = output_scope
    return mapped[kept]


def load_import_channel_names(
    source_path: Path,
    *,
    csv_sr: float | None = None,
    csv_unit: str = "V",
) -> list[str]:
    """Read channel names for one import source."""
    raw, _ = _load_raw_from_source(source_path, csv_sr=csv_sr, csv_unit=csv_unit)
    return [str(name) for name in raw.ch_names]
