"""Reproduce Table S5 from the six demo exports or replay historical imports."""

import argparse
import csv
from collections import Counter
import datetime as dt
from glob import escape
import json
from math import ceil
from pathlib import Path
import re

import mne
import numpy as np

from lfptensorpipe.app.dataset import service
from lfptensorpipe.app.dataset.record_info import RecordProvenance, imported_outputs
from lfptensorpipe.app.dataset.source_parser import (
    apply_reset_reference,
    parse_record_source,
)
from lfptensorpipe.io.medtronic.brainsense import select_recording
from lfptensorpipe.io.source_metadata import SourceMetadata
from lfptensorpipe.io.timeline import raw_relative_onsets


def _sceneray_pairs(groups):
    return tuple(
        (f"{i}_{ref}", f"{i+1}_{ref}", f"{i}_{i+1}")
        for first, ref in groups
        for i in range(first, first + 3)
    )


# The public bundle name determines the run and the signed Reset Reference rows.
RECIPES = {
    "Report_Json_Session_Report_20000929T103531": ("Medtronic1", 4, ()),
    "Report_Json_Session_Report_20010903T091857": ("Medtronic2", 3, ()),
    "PINS001_260Hz_sync_on": ("PINS1", None, (("2_4", "", "2_4"), ("6_8", "", "6_8"))),
    "PINS002_500Hz_fixed_off": (
        "PINS2",
        None,
        (
            ("8_2", "8_1", "1_2"),
            ("8_3", "8_2", "2_3"),
            ("8_4", "8_3", "3_4"),
            ("8_6", "8_5", "5_6"),
            ("8_7", "8_6", "6_7"),
            ("8_7", "", "7_8", True, False),
        ),
    ),
    "Sceneray001_418Hz_noloss": ("Sceneray1", None, _sceneray_pairs(((3, 0), (11, 8)))),
    "Sceneray002_418Hz_loss": ("Sceneray2", None, _sceneray_pairs(((0, 7), (8, 15)))),
}


def _medtronic_reference(path, number):
    """Rebuild the two simultaneous time series on their 250 ms packet grid."""
    report = json.loads(path.read_text(encoding="utf-8"))
    left, right = report["BrainSenseTimeDomain"][2 * (number - 1) : 2 * number]
    rate = left["SampleRateInHz"]
    for key in ("SampleRateInHz", "TicksInMses", "GlobalPacketSizes"):
        np.testing.assert_equal(left[key], right[key])
    ticks = np.fromstring(left["TicksInMses"], dtype=int, sep=",")
    sizes = np.fromstring(left["GlobalPacketSizes"], dtype=int, sep=",")
    slots = (ticks - ticks[0]) // 250
    # The first two deliveries determine the phase of the 62/63 alternation.
    lengths = np.resize(sizes[:2], slots[-1] + 1)
    np.testing.assert_array_equal(lengths[slots], sizes)
    missing = np.ones(len(lengths), bool)
    missing[slots] = False
    gaps = np.repeat(missing, lengths)
    data = np.zeros((2, gaps.size))
    data[:, ~gaps] = np.array([left["TimeDomainData"], right["TimeDomainData"]]) * 1e-6

    # Each selected run has one stimulation state. The first tick marks a packet end.
    power = report["BrainSenseLfp"][number - 1]
    first = power["LfpData"][0]
    settings = power["TherapySnapshot"]["Left"]
    delta_ms = (first["TicksInMs"] - ticks[0]) % (65536 * 50)
    onset = (sizes[0] - 1 + ceil(delta_ms * rate / 1000)) / rate
    label = (
        f"DBS_STIM | L {first['Left']['mA']:g} mA | R {first['Right']['mA']:g} mA"
        f" | {settings['RateInHertz']:g} Hz | {settings['PulseWidthInMicroSecond']:g} µs"
    )
    names = {
        "ONE_THREE_LEFT": "1_3_L",
        "ZERO_TWO_RIGHT": "0_2_R",
        "ZERO_TWO_LEFT": "0_2_L",
        "ONE_THREE_RIGHT": "1_3_R",
    }
    return (
        [names[c["Channel"]] for c in (left, right)],
        rate,
        data,
        gaps,
        [(label, onset)],
    )


def _parse_pins_loss_detail(detail_text: str) -> set[int]:
    """Expand a PINS ``_Para.txt`` ``Packet loss detail`` string into packet IDs."""
    lost: set[int] = set()
    cleaned = detail_text.strip()
    if not cleaned or cleaned.lower() in {"none", "na", "n/a", "-"}:
        return lost
    for token in cleaned.split(","):
        tok = token.strip()
        if not tok:
            continue
        if "~" in tok:
            lo_s, hi_s = tok.split("~", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            lost.update(range(lo, hi + 1))
        else:
            lost.add(int(tok))
    return lost


def _parse_pins_datetime(text: str) -> dt.datetime | None:
    raw = text.strip()
    if not raw:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def _pins_reference(signal_path, para_path, marker_path):
    """Reconstruct the calibrated PINS samples, loss mask and markers without the importer."""
    para_channels: tuple[str, ...] = ()
    sfreq_hz: float | None = None
    para_start_dt: dt.datetime | None = None
    declared_loss_count: int | None = None
    lost_packets: set[int] = set()

    for line in para_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        k_low = key.strip().lower()
        v_str = val.strip()
        if k_low == "sampling channel":
            para_channels = tuple(ch.strip() for ch in v_str.split(",") if ch.strip())
        elif k_low == "sampling rate":
            m_sr = re.search(r"[-+]?\d*\.?\d+", v_str)
            if m_sr is not None:
                sfreq_hz = float(m_sr.group(0))
        elif k_low == "sampling start time":
            para_start_dt = _parse_pins_datetime(v_str)
        elif k_low == "packet loss count":
            m_cnt = re.search(r"\d+", v_str)
            if m_cnt is not None:
                declared_loss_count = int(m_cnt.group(0))
        elif k_low == "packet loss detail":
            lost_packets = _parse_pins_loss_detail(v_str)

    if sfreq_hz is None or not para_channels:
        raise ValueError(f"Incomplete PINS _Para.txt metadata: {para_path}")
    if declared_loss_count is not None and len(lost_packets) != declared_loss_count:
        raise ValueError(
            f"PINS _Para.txt internal packet-loss mismatch in {para_path}: "
            f"count={declared_loss_count}, detail_len={len(lost_packets)}."
        )

    # Read raw packetized µV samples directly from EEGRealTime_*.txt
    packets_by_num: dict[int, list[list[float]]] = {}
    declared_lens: Counter[int] = Counter()
    with signal_path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        txt_channels = tuple(col.strip() for col in header[2:] if col.strip())
        n_ch = len(para_channels)
        if len(txt_channels) != n_ch:
            raise ValueError(
                f"Channel count mismatch between _Para.txt ({n_ch}) and .txt ({len(txt_channels)})."
            )
        prev_pkt: int | None = None
        for row in reader:
            if len(row) < 2 + n_ch:
                continue
            pkt_num = int(row[0].strip())
            pkt_len = int(row[1].strip())
            if pkt_num != prev_pkt:
                declared_lens[pkt_len] += 1
                prev_pkt = pkt_num
            vals = [float(row[2 + i]) for i in range(n_ch)]
            packets_by_num.setdefault(pkt_num, []).append(vals)

    if not packets_by_num:
        raise ValueError(f"No signal rows found in PINS .txt file: {signal_path}")

    mode_pkt_len = sorted(declared_lens.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)[0][0]
    max_pkt = max(max(packets_by_num.keys()), max(lost_packets) if lost_packets else 0)

    chunks: list[np.ndarray] = []
    gap_chunks: list[np.ndarray] = []
    for pkt_id in range(max_pkt + 1):
        if pkt_id in lost_packets:
            chunks.append(np.zeros((mode_pkt_len, n_ch), dtype=float))
            gap_chunks.append(np.ones((mode_pkt_len, n_ch), dtype=bool))
        elif pkt_id in packets_by_num:
            blk = np.asarray(packets_by_num[pkt_id], dtype=float)
            chunks.append(blk)
            gap_chunks.append(np.zeros(blk.shape, dtype=bool))

    data_uv = np.vstack(chunks).T
    gap_mask = np.vstack(gap_chunks).T

    # Read manual marker times on the original EEG sample clock.
    marker_onsets: list[float] = []
    marker_labels: list[str] = []
    eeg_start_dt = para_start_dt
    marker_start_dt: dt.datetime | None = None
    in_table = False
    with marker_path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            low = line.lower()
            if low.startswith("eeg sampling start time:"):
                parsed = _parse_pins_datetime(line.split(":", 1)[1])
                if parsed is not None:
                    eeg_start_dt = parsed
            elif low.startswith("marker start time:"):
                marker_start_dt = _parse_pins_datetime(line.split(":", 1)[1])
            elif low.startswith("duration,"):
                in_table = True
            elif in_table:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    hh, mm, ss = parts[0].split(":")
                    dur_s = float(int(hh) * 3600 + int(mm) * 60 + float(ss))
                    offset_s = (
                        (marker_start_dt - eeg_start_dt).total_seconds()
                        if (marker_start_dt is not None and eeg_start_dt is not None)
                        else 0.0
                    )
                    marker_onsets.append(dur_s + offset_s)
                    marker_labels.append(f"{parts[1]}_{parts[2]}")

    volts = data_uv * 1e-6
    if signal_path.parent.name == "PINS001_260Hz_sync_on":
        names = ["2_4", "6_8"]
        data = volts[[1, 5]]
    else:
        # Inputs are 8 minus contact i. The final pair is the negative of channel 7.
        names = ["1_2", "2_3", "3_4", "5_6", "6_7", "7_8"]
        data = np.vstack((np.diff(volts, axis=0)[[0, 1, 2, 4, 5]], -volts[6]))
    events = [
        (label.replace("Mannual_", "tag_manual_"), time)
        for label, time in zip(marker_labels, marker_onsets, strict=True)
    ]
    return names, sfreq_hz, data, gap_mask[0], events


def _sceneray_reference(path):
    """Read packet rows independently of the sample-row import."""
    with path.open(encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = {key: values for key, *values in (next(reader) for _ in range(7))}
    rate = float(header["Sampling Rate"][0])
    contacts = [token.split("~")[1] for token in header["Channel"] if token]
    pairs = [0, 1, 2, 4, 5, 6]
    names = [f"{contacts[i]}_{contacts[i+1]}" for i in pairs]
    rows = np.loadtxt(
        path,
        delimiter=",",
        skiprows=8,
        usecols=range(43),
        converters={2: lambda value: int(value, 0)},
    )
    indices = rows[:, 0].astype(int) - 1
    missing = np.ones(indices[-1] + 1, bool)
    missing[indices] = False
    gaps = np.repeat(missing, 5)
    volts = np.zeros((8, gaps.size))
    volts[:, ~gaps] = rows[:, 3:].reshape(-1, 8).T * 1e-6
    data = (volts[:-1] - volts[1:])[pairs]
    events = []
    for packet, ms, code in rows[rows[:, 2] != 0, :3]:
        # Tag indices count milliseconds from one within a five-sample packet.
        offset = min(4, ceil(ms * rate / 1000) - 1) if 1 <= ms <= ceil(5000 / rate) else 0
        events.append((f"tag_{int(code)}", ((packet - 1) * 5 + offset) / rate))
    return names, rate, data, gaps, events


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


def _check_fif(fif, info, reference):
    names, rate, data, gaps, events = reference
    np.testing.assert_array_equal([row.name for row in info.outputs], names)
    np.testing.assert_equal(info.source_sampling_rate_hz, rate)
    with mne.io.read_raw_fif(fif, preload=False, verbose=False) as saved:
        np.testing.assert_array_equal(saved.ch_names, names)
        stored_rate = saved.info["sfreq"]
        np.testing.assert_allclose(rate, stored_rate, rtol=1e-7, atol=0)
        expected = data.astype(np.float32)
        stored = saved.get_data().astype(np.float32)
        np.testing.assert_array_equal(expected.view(np.uint32), stored.view(np.uint32))
        stored_gap, stored_events = timeline(saved)
        np.testing.assert_array_equal(gaps, stored_gap)
        union = np.count_nonzero(gaps | stored_gap)
        np.testing.assert_array_equal([e[0] for e in events], [e[0] for e in stored_events])
        times = np.array([e[1] for e in events])
        stored_times = np.array([e[1] for e in stored_events])
        sample_offsets = np.abs(
            np.rint(times * rate) - saved.time_as_index(stored_times, use_rounding=True)
        )
        return dict(
            record=fif.parent.parent.name,
            vendor=info.import_type,
            source_channels=len(info.inputs),
            channels=len(names),
            channel_names=names,
            source_sfreq_hz=rate,
            fif_sfreq_hz=stored_rate,
            samples=int(saved.n_times),
            duration_s=saved.n_times / rate,
            gap_spans=int(np.count_nonzero(np.diff(gaps.astype(int), prepend=0) == 1)),
            gap_samples=int(gaps.sum()),
            gap_duration_s=float(gaps.sum() / rate),
            gap_percent=float(gaps.mean() * 100),
            gap_iou=np.count_nonzero(gaps & stored_gap) / union if union else 1.0,
            events=len(stored_events),
            event_labels=[e[0] for e in stored_events],
            max_event_offset_s=float(np.max(np.abs(times - stored_times), initial=0)),
            max_event_offset_samples=int(np.max(sample_offsets, initial=0)),
            max_abs_error_uv=float(np.max(np.abs(expected - stored))) * 1e6,
        )


def _parse(vendor, paths, number):
    meta = SourceMetadata()
    raw, _, _ = parse_record_source(import_type=vendor, paths=paths, source_metadata=meta)
    start = None
    if vendor == "Medtronic":
        (segment,) = (r for r in meta.recordings if r.number == number)
        raw = select_recording(raw, segment)
        start = segment.start_utc.isoformat().replace("+00:00", "Z")
    return raw, meta, start


def compare(receipt, sources):
    """Replay a saved selection against the original FIF."""
    info = RecordProvenance.read(receipt)
    paths = {}
    for filename, param in (
        (info.source_file, "file_path"),
        (info.metadata_file, "metadata_path"),
        (info.marker_file, "marker_path"),
    ):
        if filename:
            basename = filename.replace("\\", "/").rsplit("/", 1)[-1]
            (source,) = (path for path in sources.rglob(escape(basename)) if path.is_file())
            paths[param] = str(source)
    raw, _, _ = _parse(info.import_type, paths, info.recording_number)
    montage = tuple(
        (
            row.signal_channel or "",
            row.reference_channel or "",
            row.name,
            row.invert_signal,
            row.invert_reference,
        )
        for row in info.outputs
    )
    raw = apply_reset_reference(raw, montage)
    (fif,) = (p for p in receipt.parent.glob("*.fif") if not p.name.startswith("."))
    return _check_fif(fif, info, (raw.ch_names, raw.info["sfreq"], raw.get_data(), *timeline(raw)))


def discover_demo_records(sources):
    """Resolve the six Table S5 bundles by their public filenames."""
    bundles = {}
    for key, (record, _, _) in RECIPES.items():
        vendor = record.rstrip("0123456789")
        folder = sources / vendor
        if vendor == "Medtronic":
            path = folder / f"{key}.json"
        else:
            pattern = "EEGRealTime_*_Para.txt" if vendor == "PINS" else "*_uv.csv"
            matches = list((folder / key).glob(pattern))
            if not matches:
                continue
            (path,) = matches
        if path.is_file():
            bundles[key] = path
    return bundles


def _import_demo(source, recipe, root):
    record, number, montage = recipe
    vendor = record.rstrip("0123456789")
    paths = {}
    if vendor == "Sceneray":
        reference = _sceneray_reference(source)
        prefix = source.name.removesuffix("_uv.csv")
        paths["metadata_path"] = str(source.with_name(f"{prefix}.txt"))
        source = source.with_name(f"{prefix}_uv_reorg.csv")
    elif vendor == "PINS":
        para = source
        source = para.with_name(para.name.removesuffix("_Para.txt") + ".txt")
        timestamp = source.stem.rsplit("_", 1)[1]
        (marker,) = source.parent.glob(f"RealTimeMarker_*_{timestamp}.txt")
        paths["metadata_path"] = str(para)
        paths["marker_path"] = str(marker)
        reference = _pins_reference(source, para, marker)
    else:
        reference = _medtronic_reference(source, number)
    paths["file_path"] = str(source)
    raw, meta, start = _parse(vendor, paths, number)
    info = RecordProvenance.from_parsed(vendor, source, raw, meta)
    info.recording_number, info.recording_start_utc = number, start
    info.outputs = imported_outputs(raw.ch_names, montage)
    result = service.import_record_from_raw(
        project_root=root,
        subject="sub-benchmark",
        record=record,
        raw=apply_reset_reference(raw, montage),
        source_path=source,
        is_fif_input=False,
        record_info=info,
    )
    if not result.ok:
        raise RuntimeError(result.message)
    fif = result.raw_fif_path
    saved = RecordProvenance.read(fif.with_name("record_info.json"))
    if saved != info:
        raise ValueError(f"Import receipt changed for {record}.")
    return _check_fif(fif, saved, reference)


def _replay(args):
    if args.records is not None:
        records = sorted(
            f for f in args.records.rglob("*record_info.json") if not f.name.startswith(".")
        )
        if len(records) != len(RECIPES):
            raise ValueError("Table S5 requires six import receipts.")
        for receipt in records:
            yield compare(receipt, args.sources)
        return

    bundles = discover_demo_records(args.sources.resolve())
    missing = RECIPES.keys() - bundles.keys()
    if missing:
        raise ValueError(f"Missing Table S5 bundles: {sorted(missing)}")
    root = args.output.resolve()
    root.mkdir(parents=True)
    ok, message = service.create_subject(root, "sub-benchmark")
    if not ok:
        raise RuntimeError(message)
    for key, recipe in RECIPES.items():
        yield _import_demo(bundles[key], recipe, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        type=Path,
        required=True,
        help="Vendor export collection, e.g. demo/records.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Create a new project from the demo exports.")
    mode.add_argument("--records", type=Path, help="Check six existing import receipts and FIFs.")
    args = parser.parse_args()
    with mne.use_log_level("ERROR"):
        for result in _replay(args):
            if result["vendor"] == "PINS":
                outside_tolerance = result["max_event_offset_s"] > 2e-6
            else:
                outside_tolerance = result["max_event_offset_samples"] != 0
            if outside_tolerance:
                raise ValueError(
                    f"Event times differ beyond the Table S5 tolerance for {result['record']}."
                )
            print(json.dumps(result))


if __name__ == "__main__":
    main()
