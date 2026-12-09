"""Compare Table S11 vendor imports to the archived FIFs on their sample clocks."""

import argparse
import json
from glob import escape
from pathlib import Path

import mne
import numpy as np

from lfptensorpipe.app.dataset.source_parser import (
    apply_reset_reference,
    parse_record_source,
)
from lfptensorpipe.io.medtronic.brainsense import select_recording
from lfptensorpipe.io.source_metadata import SourceMetadata
from lfptensorpipe.io.timeline import raw_relative_onsets


def timeline(raw):
    gaps = np.zeros(raw.n_times, dtype=bool)
    events = []
    rate = raw.info["sfreq"]
    for onset, duration, label in zip(
        raw_relative_onsets(raw),
        raw.annotations.duration,
        raw.annotations.description,
        strict=True,
    ):
        if label.lower() == "bad_gap":
            gaps[round(onset * rate) : round((onset + duration) * rate)] = True
        else:
            events.append((label, onset))
    return gaps, events


def compare(receipt, sources):
    info = json.loads(receipt.read_text())
    paths = {}
    for key, param in (
        ("source_file", "file_path"),
        ("metadata_file", "metadata_path"),
        ("marker_file", "marker_path"),
    ):
        if info.get(key):
            basename = info[key].replace("\\", "/").rsplit("/", 1)[-1]
            (source,) = (path for path in sources.rglob(escape(basename)) if path.is_file())
            paths[param] = str(source)
    meta = SourceMetadata()
    raw, _, _ = parse_record_source(
        import_type=info["import_type"], paths=paths, source_metadata=meta
    )
    if info["import_type"] == "Medtronic":
        (segment,) = (
            r for r in meta.recordings if r.number == info["recording_number"]
        )
        raw = select_recording(raw, segment)
    montage = tuple(
        (
            row["signal_channel"] or "",
            row["reference_channel"] or "",
            row["name"],
            row.get("invert_signal", False),
            row.get("invert_reference", False),
        )
        for row in info["outputs"]
    )
    raw = apply_reset_reference(raw, montage)
    source_gap, source_events = timeline(raw)
    (fif,) = (p for p in receipt.parent.glob("*.fif") if not p.name.startswith("."))
    with mne.io.read_raw_fif(fif, preload=False, verbose=False) as archived:
        np.testing.assert_array_equal(raw.ch_names, archived.ch_names)
        np.testing.assert_allclose(
            raw.info["sfreq"], archived.info["sfreq"], rtol=1e-7, atol=0
        )
        np.testing.assert_array_equal(
            raw.get_data().astype("float32"), archived.get_data().astype("float32")
        )
        stored_gap, stored_events = timeline(archived)
        np.testing.assert_array_equal(source_gap, stored_gap)
        np.testing.assert_array_equal(
            [e[0] for e in source_events], [e[0] for e in stored_events]
        )
        # FIF annotation onsets have lower precision than the original timestamps.
        source_times = np.array([e[1] for e in source_events])
        stored_times = np.array([e[1] for e in stored_events])
        sample_offsets = np.abs(
            raw.time_as_index(source_times, use_rounding=True)
            - archived.time_as_index(stored_times, use_rounding=True)
        )
        return dict(
            vendor=info["import_type"],
            channels=len(raw.ch_names),
            samples=int(raw.n_times),
            gap_samples=int(source_gap.sum()),
            events=len(stored_events),
            max_event_offset_s=float(np.max(np.abs(source_times - stored_times), initial=0)),
            max_event_offset_samples=int(np.max(sample_offsets, initial=0)),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records",
        type=Path,
        required=True,
        help="Directories of the six source receipts and FIFs.",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        required=True,
        help="Authorized native vendor export collection.",
    )
    args = parser.parse_args()
    records = sorted(
        f for f in args.records.rglob("*record_info.json") if not f.name.startswith(".")
    )
    if len(records) != 6:
        raise ValueError("Table S11 requires six import receipts.")
    for receipt in records:
        result = compare(receipt, args.sources)
        if result["vendor"] == "PINS":
            outside_tolerance = result["max_event_offset_s"] > 2e-6
        else:
            outside_tolerance = result["max_event_offset_samples"] != 0
        if outside_tolerance:
            raise ValueError("Event times differ beyond the Table S11 tolerance.")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
