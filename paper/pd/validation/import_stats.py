"""Cross-vendor import validation statistics and environment-decoupled adapters.

Evaluates LFP-TensorPipe ingestion across all three DBS vendors stored under
``/Volumes/VAL/pd/demo/``:

- **Medtronic** (Percept PC/RC JSON reports) vs. DBScope, ALFA, BRAVO, DBSsync
  (cross-tool agreement).
- **PINS** (G106RS + S502 4-file clinical bundles) vs. independent
  ``vendor_sidecar`` reconstruction from ``_Para.txt`` (including
  ``Part 4: Packet loss``) and ``RealTimeMarker_*.txt`` (vendor sidecar
  consistency; ``NNSR_TOOLBOX`` excluded due to closed-source ``.data`` framing
  and off-by-one NaN defects).
- **SceneRay** (SR1101-16 paired recordings) comparing native ``_uv.csv``
  (packet-row) against ``_uv_reorg.csv`` (sample-row) parsing (dual-export
  consistency).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
import csv
from dataclasses import dataclass, field
import datetime as dt
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from lfptensorpipe.io.medtronic.brainsense import (
    ParseError as MedtronicParseError,
    _normalize_channel_name as _normalize_medtronic_channel,
    parse as parse_medtronic,
    select_recording as select_medtronic_recording,
)
from lfptensorpipe.io.pins.brainsense import (
    ParseError as PinsParseError,
    _normalize_channel_name as _normalize_pins_channel,
    parse as parse_pins,
)
from lfptensorpipe.io.sceneray.brainsense import (
    ParseError as SceneRayParseError,
    _normalize_channel_token as _normalize_sceneray_channel,
    parse as parse_sceneray,
)
from lfptensorpipe.io.source_metadata import SourceMetadata
from paper.pd.paths import is_appledouble_path

DEFAULT_DEMO_ROOT = Path("/Volumes/VAL/pd/demo")

# Corrupted Perceive MockData JSONs with digit-randomized GlobalSequences and
# GlobalPacketSizes (sum(GlobalPacketSizes) != len(TimeDomainData) and duplicate
# (seq, tick) headers) excluded from the clinical Medtronic benchmark by default.
DEFAULT_EXCLUDED_RECORDS: frozenset[str] = frozenset(
    {
        "Report_Json_Session_Report_MOCK2",
        "Report_Json_Session_Report_MOCK6",
        "Report_Json_Session_Report_MOCK8",
        "Report_Json_Session_Report_MOCK10",
        "Report_Json_Session_Report_MOCK14",
    }
)

VENDOR_ORDER: tuple[str, ...] = ("Medtronic", "PINS", "SceneRay")

VENDOR_COMPARATORS: dict[str, tuple[str, ...]] = {
    "Medtronic": ("DBScope", "ALFA", "BRAVO", "DBSsync"),
    "PINS": ("vendor_sidecar",),
    "SceneRay": ("uv_reorg",),
}

CONTRACT_CHECKS: tuple[str, ...] = (
    "Channels",
    "Sampling rate",
    "Sample count",
    "Unit / scale",
    "Packet loss",
    "Waveform",
)

UNIT_TO_UV: dict[str, float] = {
    "uv": 1.0,
    "µv": 1.0,
    "μv": 1.0,
    "microvolt": 1.0,
    "microvolts": 1.0,
    "mv": 1e3,
    "millivolt": 1e3,
    "millivolts": 1e3,
    "v": 1e6,
    "volt": 1e6,
    "volts": 1e6,
}

_NON_SIGNAL_CSV_COLS: frozenset[str] = frozenset(
    {
        "time",
        "time (s)",
        "time_s",
        "time_bjs",
        "timestamp",
        "sample",
        "index",
        "packet num",
        "packet index",
        "packet length",
        "tag code",
        "tag index",
    }
)

_PERCEIVE_LFP_RE = re.compile(
    r"^(?:LFP_)?([LR])_(\d+[A-Z]?)(\d+[A-Z]?)(?:_.*)?$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class DemoRecordSpec:
    """Descriptor for one vendor recording discovered under ``demo_root``."""

    vendor: str
    record_id: str
    subject: str
    task: str
    primary_path: Path
    comparator_paths: dict[str, Path] = field(default_factory=dict)
    sidecar_paths: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class ImportedRecord:
    """Standardized recording representation shared by native and external loaders."""

    vendor: str
    record_id: str
    tool: str
    status: str = "ok"
    sfreq_hz: float | None = None
    ch_names: tuple[str, ...] = ()
    data_uv: np.ndarray | None = None
    declared_unit: str = "uV"
    gap_mask: np.ndarray | None = None
    gap_policy: str = "unknown"
    marker_onsets_s: tuple[float, ...] = ()
    marker_labels: tuple[str, ...] = ()
    error_message: str | None = None
    run_index: int | None = None


@dataclass(frozen=True)
class ImportComparisonResult:
    """Pairwise comparison output between a reference and comparator record."""

    record_summary: dict[str, Any]
    channel_metrics: pd.DataFrame
    window_traces: pd.DataFrame | None = None


@dataclass(frozen=True)
class ImportBenchmarkBundle:
    """Aggregated tables produced by an import validation run."""

    record_df: pd.DataFrame
    channel_df: pd.DataFrame
    summary_df: pd.DataFrame
    contract_summary_df: pd.DataFrame
    contract_record_df: pd.DataFrame
    trace_df: pd.DataFrame


def _unit_scale_to_uv(unit: str | None) -> float:
    if unit is None or not str(unit).strip():
        return 1.0
    key = str(unit).strip().lower()
    if key not in UNIT_TO_UV:
        raise ValueError(
            f"Unsupported voltage unit {unit!r}. Expected one of {sorted(UNIT_TO_UV)}."
        )
    return UNIT_TO_UV[key]


def _coerce_2d_signal(data: Any, n_channels: int | None = None) -> np.ndarray:
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D signal array, got shape {arr.shape}.")
    if n_channels is not None and arr.shape[0] != n_channels:
        if arr.shape[1] == n_channels:
            arr = arr.T
        else:
            raise ValueError(
                f"Signal shape {arr.shape} does not match {n_channels} channel names."
            )
    return np.ascontiguousarray(arr, dtype=float)


def _coerce_gap_mask(
    mask: Any,
    shape: tuple[int, int],
    data_uv: np.ndarray,
) -> np.ndarray:
    n_channels, n_samples = shape
    non_finite = ~np.isfinite(data_uv)
    if mask is None:
        return non_finite
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim == 1:
        if arr.size != n_samples:
            raise ValueError(
                f"1D gap_mask length {arr.size} does not match n_samples={n_samples}."
            )
        arr = np.broadcast_to(arr[np.newaxis, :], shape).copy()
    elif arr.ndim == 2:
        if arr.shape == shape:
            arr = arr.copy()
        elif arr.shape == (n_samples, n_channels):
            arr = arr.T.copy()
        else:
            raise ValueError(
                f"2D gap_mask shape {arr.shape} does not match signal shape {shape}."
            )
    else:
        raise ValueError(f"Expected 1D or 2D gap_mask, got shape {arr.shape}.")
    return arr | non_finite


def normalize_channel_key(name: str, vendor: str) -> str:
    """Map vendor and external-toolbox channel strings to a canonical comparison key."""
    raw = str(name).strip()
    if not raw:
        return ""
    vendor_key = vendor.strip().lower()

    if vendor_key == "medtronic":
        m_perceive = _PERCEIVE_LFP_RE.fullmatch(raw)
        if m_perceive is not None:
            side = m_perceive.group(1).upper()
            c1 = m_perceive.group(2).upper()
            c2 = m_perceive.group(3).upper()
            return f"{c1}_{c2}_{side}"
        cleaned = re.sub(
            r"^(?:CHANNEL_|LFP_(?:BIPOLAR_|STN_)?)", "", raw, flags=re.IGNORECASE
        )
        cleaned = re.sub(r"[\s-]+", "_", cleaned).strip("_")
        try:
            return _normalize_medtronic_channel(cleaned, version="validation")
        except MedtronicParseError:
            return cleaned.upper()

    if vendor_key == "pins":
        try:
            return _normalize_pins_channel(raw)
        except PinsParseError:
            pass
        m_plus = re.fullmatch(
            r"(?:CH\d+_)?([0-9A-Za-z]+)\+([0-9A-Za-z]+)-(?:_([LR]))?",
            raw,
            flags=re.IGNORECASE,
        )
        if m_plus is not None:
            out = f"{m_plus.group(1)}_{m_plus.group(2)}"
            if m_plus.group(3):
                out = f"{out}_{m_plus.group(3).upper()}"
            return out
        return raw.replace("-", "_")

    if vendor_key == "sceneray":
        return _normalize_sceneray_channel(raw)

    return raw


def discover_demo_records(
    demo_root: str | Path = DEFAULT_DEMO_ROOT,
    *,
    exclude_records: Collection[str] | None = DEFAULT_EXCLUDED_RECORDS,
) -> list[DemoRecordSpec]:
    """Discover Medtronic, PINS, and SceneRay records under ``demo_root``."""
    root = Path(demo_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Demo root does not exist: {root}")
    excluded = frozenset(exclude_records) if exclude_records else frozenset()

    specs: list[DemoRecordSpec] = []

    # 1. Medtronic JSON reports
    med_dir = root / "Medtronic"
    if med_dir.is_dir():
        for json_path in sorted(med_dir.glob("*.json")):
            if is_appledouble_path(json_path) or json_path.stem in excluded:
                continue
            specs.append(
                DemoRecordSpec(
                    vendor="Medtronic",
                    record_id=json_path.stem,
                    subject=json_path.stem,
                    task="brainsense",
                    primary_path=json_path,
                )
            )

    # 2. PINS 4-file clinical bundles
    pins_dir = root / "PINS"
    if pins_dir.is_dir():
        for bundle_dir in sorted(p for p in pins_dir.iterdir() if p.is_dir()):
            if is_appledouble_path(bundle_dir):
                continue
            txt_candidates = sorted(
                p
                for p in bundle_dir.glob("EEGRealTime_*.txt")
                if not is_appledouble_path(p) and not p.name.endswith("_Para.txt")
            )
            if not txt_candidates:
                continue
            primary = txt_candidates[0]
            parts = primary.stem.split("_")
            subject = parts[1] if len(parts) > 1 else bundle_dir.name
            rate_tok = parts[2] if len(parts) > 2 else "unknown"
            sidecars: dict[str, Path] = {}
            para = primary.with_name(f"{primary.stem}_Para.txt")
            if para.is_file():
                sidecars["para_txt"] = para
            timestamp = parts[-1]
            markers = sorted(
                p
                for p in bundle_dir.glob(f"RealTimeMarker_*_{timestamp}.txt")
                if not is_appledouble_path(p)
            )
            if markers:
                sidecars["marker_txt"] = markers[0]
            comp_paths: dict[str, Path] = {}
            if para.is_file():
                comp_paths["vendor_sidecar"] = para
            specs.append(
                DemoRecordSpec(
                    vendor="PINS",
                    record_id=bundle_dir.name,
                    subject=subject,
                    task=rate_tok,
                    primary_path=primary,
                    comparator_paths=comp_paths,
                    sidecar_paths=sidecars,
                )
            )

    # 3. SceneRay paired _uv.csv and _uv_reorg.csv recordings
    sr_dir = root / "Sceneray"
    if not sr_dir.is_dir():
        sr_dir = root / "SceneRay"
    if sr_dir.is_dir():
        for uv_path in sorted(sr_dir.rglob("*_uv.csv")):
            if is_appledouble_path(uv_path):
                continue
            stem_base = uv_path.name.removesuffix("_uv.csv")
            reorg_path = uv_path.with_name(f"{stem_base}_uv_reorg.csv")
            txt_path = uv_path.with_name(f"{stem_base}.txt")
            rel_parts = uv_path.relative_to(sr_dir).parts
            subject = rel_parts[0] if len(rel_parts) >= 3 else "unknown"
            task = rel_parts[1] if len(rel_parts) >= 3 else uv_path.parent.name
            record_id = f"{subject}/{task}/{stem_base}"
            comp_paths = {"uv_reorg": reorg_path} if reorg_path.is_file() else {}
            sidecars = {"meta_txt": txt_path} if txt_path.is_file() else {}
            specs.append(
                DemoRecordSpec(
                    vendor="SceneRay",
                    record_id=record_id,
                    subject=subject,
                    task=task,
                    primary_path=uv_path,
                    comparator_paths=comp_paths,
                    sidecar_paths=sidecars,
                )
            )

    return specs


def _raw_to_imported_record(
    raw: Any,
    *,
    vendor: str,
    record_id: str,
    tool: str,
    gap_policy: str = "zero_fill+BAD_gap",
    declared_unit: str = "V",
    run_index: int | None = None,
) -> ImportedRecord:
    sfreq_hz = float(raw.info["sfreq"])
    ch_names = tuple(str(ch) for ch in raw.ch_names)
    data_v = np.asarray(raw.get_data(), dtype=float)
    data_uv = data_v * _unit_scale_to_uv(declared_unit)
    n_channels, n_samples = data_uv.shape
    ch_idx = {name: i for i, name in enumerate(ch_names)}

    gap_mask = ~np.isfinite(data_uv)
    marker_onsets: list[float] = []
    marker_labels: list[str] = []

    ann = raw.annotations
    for onset, duration, desc, scope in zip(
        ann.onset, ann.duration, ann.description, ann.ch_names
    ):
        label = str(desc)
        if label.startswith("BAD_gap") or label.startswith("BAD_empty"):
            start = max(0, min(n_samples, int(round(float(onset) * sfreq_hz))))
            stop = max(
                start,
                min(n_samples, int(round((float(onset) + float(duration)) * sfreq_hz))),
            )
            if stop > start:
                if scope:
                    for ch_name in scope:
                        if ch_name in ch_idx:
                            gap_mask[ch_idx[ch_name], start:stop] = True
                else:
                    gap_mask[:, start:stop] = True
        elif not label.startswith("BAD_"):
            marker_onsets.append(float(onset))
            marker_labels.append(label)

    return ImportedRecord(
        vendor=vendor,
        record_id=record_id,
        tool=tool,
        status="ok",
        sfreq_hz=sfreq_hz,
        ch_names=ch_names,
        data_uv=data_uv,
        declared_unit=declared_unit,
        gap_mask=gap_mask,
        gap_policy=gap_policy,
        marker_onsets_s=tuple(marker_onsets),
        marker_labels=tuple(marker_labels),
        run_index=run_index,
    )


def load_lfptensorpipe_record(
    spec: DemoRecordSpec,
    *,
    variant: str = "primary",
    run_index: int | None = None,
    tool_name: str | None = None,
) -> ImportedRecord:
    """Parse one ``DemoRecordSpec`` natively with LFP-TensorPipe's vendor parser."""
    vendor_key = spec.vendor.strip().lower()
    tool = tool_name or (
        "uv_reorg" if (vendor_key == "sceneray" and variant == "reorg") else "LFP-TensorPipe"
    )

    if vendor_key == "medtronic":
        meta = SourceMetadata()
        resolved_id = (
            f"{spec.record_id}#run{run_index}"
            if run_index is not None
            else spec.record_id
        )
        try:
            raw, _ = parse_medtronic(
                {"file_path": str(spec.primary_path)},
                source_metadata=meta,
            )
        except MedtronicParseError as exc:
            is_unsupported = "BrainSenseTimeDomain" in exc.message
            return ImportedRecord(
                vendor=spec.vendor,
                record_id=resolved_id,
                tool=tool,
                status="unsupported" if is_unsupported else "error",
                error_message=str(exc),
                run_index=run_index,
            )
        if run_index is not None:
            if run_index < 0 or run_index >= len(meta.recordings):
                raise IndexError(
                    f"run_index={run_index} out of bounds for {spec.record_id} "
                    f"({len(meta.recordings)} recordings)."
                )
            raw = select_medtronic_recording(raw, meta.recordings[run_index])
        return _raw_to_imported_record(
            raw,
            vendor=spec.vendor,
            record_id=resolved_id,
            tool=tool,
            run_index=run_index,
        )

    if vendor_key == "pins":
        paths: dict[str, str] = {"file_path": str(spec.primary_path)}
        if "para_txt" in spec.sidecar_paths:
            paths["metadata_path"] = str(spec.sidecar_paths["para_txt"])
        if "marker_txt" in spec.sidecar_paths:
            paths["marker_path"] = str(spec.sidecar_paths["marker_txt"])
        try:
            raw, _ = parse_pins(paths)
        except PinsParseError as exc:
            return ImportedRecord(
                vendor=spec.vendor,
                record_id=spec.record_id,
                tool=tool,
                status="error",
                error_message=str(exc),
            )
        return _raw_to_imported_record(
            raw,
            vendor=spec.vendor,
            record_id=spec.record_id,
            tool=tool,
        )

    if vendor_key == "sceneray":
        if variant == "reorg":
            if "uv_reorg" not in spec.comparator_paths:
                return ImportedRecord(
                    vendor=spec.vendor,
                    record_id=spec.record_id,
                    tool=tool,
                    status="unsupported",
                    error_message="Missing paired _uv_reorg.csv file.",
                )
            csv_path = spec.comparator_paths["uv_reorg"]
        else:
            csv_path = spec.primary_path
        paths = {"file_path": str(csv_path)}
        if "meta_txt" in spec.sidecar_paths:
            paths["metadata_path"] = str(spec.sidecar_paths["meta_txt"])
        try:
            raw, _ = parse_sceneray(paths)
        except SceneRayParseError as exc:
            return ImportedRecord(
                vendor=spec.vendor,
                record_id=spec.record_id,
                tool=tool,
                status="error",
                error_message=str(exc),
            )
        return _raw_to_imported_record(
            raw,
            vendor=spec.vendor,
            record_id=spec.record_id,
            tool=tool,
        )

    raise ValueError(f"Unsupported vendor: {spec.vendor!r}")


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


def load_pins_sidecar_record(
    spec: DemoRecordSpec,
    *,
    tool_name: str = "vendor_sidecar",
) -> ImportedRecord:
    """Reconstruct an independent PINS reference directly from vendor sidecars.

    Reads ``*_Para.txt`` (``Sampling channel``, ``Sampling rate``, and
    ``Part 4: Packet loss`` count/detail), raw ``EEGRealTime_*.txt`` µV packets,
    and ``RealTimeMarker_*.txt`` without calling ``lfptensorpipe.io.pins`` so
    ``compare_imported_records`` independently verifies channel mapping,
    sampling rate, sample count, ``BAD_gap`` masks against ``_Para.txt``'s
    declared packet-loss list, µV scale/waveform, and marker alignment.
    """
    para_path = spec.sidecar_paths.get("para_txt") or spec.comparator_paths.get("vendor_sidecar")
    if para_path is None or not Path(para_path).is_file():
        return ImportedRecord(
            vendor=spec.vendor,
            record_id=spec.record_id,
            tool=tool_name,
            status="unsupported",
            error_message="Missing PINS _Para.txt sidecar.",
        )

    para_channels: tuple[str, ...] = ()
    sfreq_hz: float | None = None
    para_start_dt: dt.datetime | None = None
    declared_loss_count: int | None = None
    lost_packets: set[int] = set()

    for line in Path(para_path).read_text(encoding="utf-8", errors="ignore").splitlines():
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
    with Path(spec.primary_path).open("r", encoding="utf-8", errors="ignore", newline="") as fh:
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
        raise ValueError(f"No signal rows found in PINS .txt file: {spec.primary_path}")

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

    # Read RealTimeMarker_*.txt independently if present
    marker_onsets: list[float] = []
    marker_labels: list[str] = []
    marker_path = spec.sidecar_paths.get("marker_txt")
    if marker_path is not None and Path(marker_path).is_file():
        eeg_start_dt = para_start_dt
        marker_start_dt: dt.datetime | None = None
        in_table = False
        with Path(marker_path).open("r", encoding="utf-8", errors="ignore", newline="") as fh:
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

    return ImportedRecord(
        vendor=spec.vendor,
        record_id=spec.record_id,
        tool=tool_name,
        status="ok",
        sfreq_hz=sfreq_hz,
        ch_names=para_channels,
        data_uv=np.ascontiguousarray(data_uv, dtype=float),
        declared_unit="uV",
        gap_mask=gap_mask,
        gap_policy="zero_fill+para_loss_detail",
        marker_onsets_s=tuple(marker_onsets),
        marker_labels=tuple(marker_labels),
    )


def _extract_mat_field(container: Any, candidates: Sequence[str]) -> Any:
    if isinstance(container, Mapping):
        lower_map = {str(k).lower(): v for k, v in container.items() if not str(k).startswith("__")}
        for key in candidates:
            if key.lower() in lower_map:
                return lower_map[key.lower()]
        return None
    for key in candidates:
        if hasattr(container, key):
            return getattr(container, key)
    return None


def _coerce_str_tuple(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw.strip(),)
    arr = np.asarray(raw, dtype=object).ravel()
    return tuple(str(item).strip() for item in arr if str(item).strip())


def _load_mat_record(
    path: Path,
    *,
    vendor: str,
    record_id: str,
    tool: str,
    unit: str | None,
    gap_policy: str | None,
    sfreq_hz: float | None,
) -> ImportedRecord:
    from scipy.io import loadmat

    mat = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    payload: Any = mat
    non_meta = {k: v for k, v in mat.items() if not k.startswith("__")}
    if len(non_meta) == 1:
        sole = next(iter(non_meta.values()))
        if not isinstance(sole, np.ndarray) or sole.dtype == object:
            payload = sole

    microvolts = _extract_mat_field(payload, ("data_uv",))
    raw_data = microvolts if microvolts is not None else _extract_mat_field(payload, ("data", "lfp", "signal", "trial"))
    if isinstance(raw_data, np.ndarray) and raw_data.dtype == object and raw_data.size > 0:
        # FieldTrip cell array of trials: pick the first or concatenate single trial.
        items = [np.asarray(x, dtype=float) for x in raw_data.ravel()]
        raw_data = items[0] if len(items) == 1 else np.concatenate(items, axis=-1)
    if raw_data is None:
        raise ValueError(f"Could not find signal array in MAT file: {path}")

    ch_raw = _extract_mat_field(payload, ("ch_names", "channels", "label", "ch_labels"))
    ch_names = _coerce_str_tuple(ch_raw)
    sr_raw = _extract_mat_field(payload, ("sfreq_hz", "sfreq", "fsample", "fs", "SampleRate"))
    sr_val = float(sfreq_hz if sfreq_hz is not None else sr_raw)

    unit_raw = _extract_mat_field(payload, ("unit", "declared_unit", "units"))
    declared_unit = str(unit if unit is not None else (unit_raw or "uV")).strip()
    scale = 1.0 if microvolts is not None and unit is None else _unit_scale_to_uv(declared_unit)

    data_uv = _coerce_2d_signal(raw_data, n_channels=len(ch_names) or None) * scale
    if not ch_names:
        ch_names = tuple(f"CH{i + 1}" for i in range(data_uv.shape[0]))

    raw_mask = _extract_mat_field(payload, ("gap_mask", "bad_mask", "missing_mask"))
    gap_mask = _coerce_gap_mask(raw_mask, data_uv.shape, data_uv)

    policy_raw = _extract_mat_field(payload, ("gap_policy",))
    if gap_policy is not None:
        resolved_policy = gap_policy
    elif policy_raw is not None:
        resolved_policy = str(policy_raw).strip()
    elif np.any(~np.isfinite(data_uv)):
        resolved_policy = "nan_fill"
    else:
        resolved_policy = "unknown"

    m_onsets_raw = _extract_mat_field(payload, ("marker_onsets_s", "event_times_s"))
    m_labels_raw = _extract_mat_field(payload, ("marker_labels", "event_labels"))
    m_onsets = (
        tuple(float(v) for v in np.asarray(m_onsets_raw, dtype=float).ravel())
        if m_onsets_raw is not None
        else ()
    )
    m_labels = _coerce_str_tuple(m_labels_raw)

    return ImportedRecord(
        vendor=vendor,
        record_id=record_id,
        tool=tool,
        status="ok",
        sfreq_hz=sr_val,
        ch_names=ch_names,
        data_uv=data_uv,
        declared_unit=declared_unit,
        gap_mask=gap_mask,
        gap_policy=resolved_policy,
        marker_onsets_s=m_onsets,
        marker_labels=m_labels,
    )


def load_external_record(
    source: ImportedRecord | Mapping[str, Any] | str | Path,
    *,
    vendor: str,
    record_id: str,
    tool: str,
    sfreq_hz: float | None = None,
    unit: str | None = None,
    gap_policy: str | None = None,
) -> ImportedRecord:
    """Load an external comparator export (``.npz``, ``.fif``, ``.mat``, ``.csv``, or dict)."""
    if isinstance(source, ImportedRecord):
        return source

    if isinstance(source, Mapping):
        status = str(source.get("status", "ok")).strip()
        if status != "ok":
            return ImportedRecord(
                vendor=vendor,
                record_id=record_id,
                tool=tool,
                status=status,
                error_message=source.get("error_message"),
            )
        ch_names = _coerce_str_tuple(source.get("ch_names"))
        declared_unit = str(unit if unit is not None else source.get("declared_unit", source.get("unit", "uV")))
        scale = _unit_scale_to_uv(declared_unit)
        raw_sig = source["data_uv"] if "data_uv" in source else source["data"]
        if "data_uv" in source and unit is None:
            scale = 1.0
        data_uv = _coerce_2d_signal(raw_sig, n_channels=len(ch_names) or None) * scale
        if not ch_names:
            ch_names = tuple(f"CH{i + 1}" for i in range(data_uv.shape[0]))
        sr_val = float(sfreq_hz if sfreq_hz is not None else source["sfreq_hz"])
        gap_mask = _coerce_gap_mask(source.get("gap_mask"), data_uv.shape, data_uv)
        resolved_policy = str(
            gap_policy
            if gap_policy is not None
            else source.get("gap_policy", "nan_fill" if np.any(~np.isfinite(data_uv)) else "unknown")
        )
        m_onsets = tuple(float(v) for v in source.get("marker_onsets_s", ()))
        m_labels = tuple(str(v) for v in source.get("marker_labels", ()))
        return ImportedRecord(
            vendor=vendor,
            record_id=record_id,
            tool=tool,
            status="ok",
            sfreq_hz=sr_val,
            ch_names=ch_names,
            data_uv=data_uv,
            declared_unit=declared_unit,
            gap_mask=gap_mask,
            gap_policy=resolved_policy,
            marker_onsets_s=m_onsets,
            marker_labels=m_labels,
        )

    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Comparator export file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".fif":
        import mne

        raw = mne.io.read_raw_fif(str(path), preload=True, verbose=False)
        return _raw_to_imported_record(
            raw,
            vendor=vendor,
            record_id=record_id,
            tool=tool,
            gap_policy=gap_policy or "fif_annotations",
            declared_unit=unit or "V",
        )

    if suffix == ".npz":
        with np.load(path, allow_pickle=True) as npz:
            payload = {key: npz[key] for key in npz.files}
        status = str(payload["status"].item()) if "status" in payload else "ok"
        if status != "ok":
            err = str(payload["error_message"].item()) if "error_message" in payload else None
            return ImportedRecord(
                vendor=vendor,
                record_id=record_id,
                tool=tool,
                status=status,
                error_message=err,
            )
        ch_names = _coerce_str_tuple(payload.get("ch_names"))
        declared_unit = str(
            unit
            if unit is not None
            else (payload["unit"].item() if "unit" in payload else "uV")
        )
        scale = _unit_scale_to_uv(declared_unit)
        raw_sig = payload["data_uv"] if "data_uv" in payload else payload["data"]
        if "data_uv" in payload and unit is None:
            scale = 1.0
        data_uv = _coerce_2d_signal(raw_sig, n_channels=len(ch_names) or None) * scale
        if not ch_names:
            ch_names = tuple(f"CH{i + 1}" for i in range(data_uv.shape[0]))
        sr_key = "sfreq_hz" if "sfreq_hz" in payload else "sfreq"
        sr_val = float(sfreq_hz if sfreq_hz is not None else np.asarray(payload[sr_key]).item())
        gap_mask = _coerce_gap_mask(payload.get("gap_mask"), data_uv.shape, data_uv)
        resolved_policy = (
            gap_policy
            if gap_policy is not None
            else (
                str(payload["gap_policy"].item())
                if "gap_policy" in payload
                else ("nan_fill" if np.any(~np.isfinite(data_uv)) else "unknown")
            )
        )
        m_onsets = (
            tuple(float(v) for v in np.asarray(payload["marker_onsets_s"], dtype=float).ravel())
            if "marker_onsets_s" in payload
            else ()
        )
        m_labels = _coerce_str_tuple(payload.get("marker_labels"))
        return ImportedRecord(
            vendor=vendor,
            record_id=record_id,
            tool=tool,
            status="ok",
            sfreq_hz=sr_val,
            ch_names=ch_names,
            data_uv=data_uv,
            declared_unit=declared_unit,
            gap_mask=gap_mask,
            gap_policy=resolved_policy,
            marker_onsets_s=m_onsets,
            marker_labels=m_labels,
        )

    if suffix == ".mat":
        return _load_mat_record(
            path,
            vendor=vendor,
            record_id=record_id,
            tool=tool,
            unit=unit,
            gap_policy=gap_policy,
            sfreq_hz=sfreq_hz,
        )

    if suffix == ".csv":
        meta_path = path.with_name(f"{path.stem}_meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        df = pd.read_csv(path)
        sig_cols = [
            col for col in df.columns if str(col).strip().lower() not in _NON_SIGNAL_CSV_COLS
        ]
        if not sig_cols:
            raise ValueError(f"No signal columns found in CSV export: {path}")
        declared_unit = str(unit if unit is not None else meta.get("unit", "uV"))
        scale = _unit_scale_to_uv(declared_unit)
        data_uv = df[sig_cols].to_numpy(dtype=float).T * scale
        sr_val = sfreq_hz if sfreq_hz is not None else meta.get("sfreq_hz")
        if sr_val is None:
            time_cols = [c for c in df.columns if str(c).strip().lower() in {"time", "time (s)", "time_s"}]
            if time_cols and len(df) > 1:
                dt_vals = np.diff(pd.to_numeric(df[time_cols[0]], errors="coerce").to_numpy(dtype=float))
                dt_pos = dt_vals[np.isfinite(dt_vals) & (dt_vals > 0)]
                if dt_pos.size:
                    sr_val = float(1.0 / np.median(dt_pos))
        if sr_val is None:
            raise ValueError(f"Sampling rate unavailable for CSV export: {path}")
        gap_mask = _coerce_gap_mask(None, data_uv.shape, data_uv)
        resolved_policy = str(
            gap_policy
            if gap_policy is not None
            else meta.get("gap_policy", "nan_fill" if np.any(gap_mask) else "unknown")
        )
        return ImportedRecord(
            vendor=vendor,
            record_id=record_id,
            tool=tool,
            status="ok",
            sfreq_hz=float(sr_val),
            ch_names=tuple(str(c).strip() for c in sig_cols),
            data_uv=data_uv,
            declared_unit=declared_unit,
            gap_mask=gap_mask,
            gap_policy=resolved_policy,
            marker_onsets_s=tuple(float(v) for v in meta.get("marker_onsets_s", ())),
            marker_labels=tuple(str(v) for v in meta.get("marker_labels", ())),
        )

    raise ValueError(f"Unsupported external export file extension: {path.suffix!r}")


def _parse_optional_run_index(raw: Any) -> int | None:
    if raw is None or pd.isna(raw):
        return None
    text = str(raw).strip()
    if not text:
        return None
    return int(float(text))


def load_external_manifest(
    manifest_path: str | Path,
) -> dict[tuple[str, str, str], ImportedRecord]:
    """Load comparator exports listed in a CSV or JSON manifest.

    Expected fields per row: ``vendor``, ``record_id``, ``comparator``,
    ``path`` (empty allowed when ``status != 'ok'``), plus optional
    ``run_index`` (0-based segment index for multi-run Medtronic JSONs),
    ``sfreq_hz``, ``unit``, ``gap_policy``, ``status``, and ``error_message``.
    """
    mpath = Path(manifest_path).expanduser().resolve()
    if mpath.suffix.lower() == ".json":
        rows = json.loads(mpath.read_text(encoding="utf-8"))
        df = pd.DataFrame(rows)
    else:
        df = pd.read_csv(mpath)

    required = {"vendor", "record_id", "comparator"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Manifest {mpath} is missing required columns: {sorted(missing)}")

    out: dict[tuple[str, str, str], ImportedRecord] = {}
    for _, row in df.iterrows():
        vendor = str(row["vendor"]).strip()
        base_record_id = str(row["record_id"]).strip()
        run_index = _parse_optional_run_index(row.get("run_index"))
        record_id = (
            f"{base_record_id}#run{run_index}"
            if (run_index is not None and "#run" not in base_record_id)
            else base_record_id
        )
        comparator = str(row["comparator"]).strip()
        status = str(row.get("status", "ok")).strip() if pd.notna(row.get("status", "ok")) else "ok"
        raw_path = row.get("path")
        if status != "ok" or pd.isna(raw_path) or not str(raw_path).strip():
            err_raw = row.get("error_message")
            out[(vendor, record_id, comparator)] = ImportedRecord(
                vendor=vendor,
                record_id=record_id,
                tool=comparator,
                status=status if status != "ok" else "error",
                error_message=None if pd.isna(err_raw) else str(err_raw),
                run_index=run_index,
            )
            continue
        p = Path(str(raw_path).strip())
        if not p.is_absolute():
            p = (mpath.parent / p).resolve()
        sr_raw = row.get("sfreq_hz")
        unit_raw = row.get("unit")
        policy_raw = row.get("gap_policy")
        loaded = load_external_record(
            p,
            vendor=vendor,
            record_id=record_id,
            tool=comparator,
            sfreq_hz=None if pd.isna(sr_raw) else float(sr_raw),
            unit=None if pd.isna(unit_raw) else str(unit_raw).strip(),
            gap_policy=None if pd.isna(policy_raw) else str(policy_raw).strip(),
        )
        out[(vendor, record_id, comparator)] = ImportedRecord(
            vendor=loaded.vendor,
            record_id=loaded.record_id,
            tool=loaded.tool,
            status=loaded.status,
            sfreq_hz=loaded.sfreq_hz,
            ch_names=loaded.ch_names,
            data_uv=loaded.data_uv,
            declared_unit=loaded.declared_unit,
            gap_mask=loaded.gap_mask,
            gap_policy=loaded.gap_policy,
            marker_onsets_s=loaded.marker_onsets_s,
            marker_labels=loaded.marker_labels,
            error_message=loaded.error_message,
            run_index=run_index,
        )
    return out


def write_external_manifest_template(
    demo_root: str | Path = DEFAULT_DEMO_ROOT,
    output_path: str | Path | None = None,
    *,
    medtronic_comparators: Sequence[str] = VENDOR_COMPARATORS["Medtronic"],
    pins_comparators: Sequence[str] = (),
) -> pd.DataFrame:
    """Inspect external comparator records under ``demo_root`` and build a manifest scaffold.

    Expands each parseable Medtronic JSON into its individual streaming runs
    (``run_index = 0..k-1``) and records unsupported reports (e.g., ``MOCK9``)
    with ``run_index = ""`` so external exports can be filled in directly.
    PINS ``vendor_sidecar`` and SceneRay ``uv_reorg`` run natively without
    external manifest entries unless ``pins_comparators`` is explicitly supplied.
    """
    specs = discover_demo_records(demo_root)
    rows: list[dict[str, Any]] = []

    for spec in specs:
        if spec.vendor == "Medtronic":
            meta = SourceMetadata()
            try:
                parse_medtronic({"file_path": str(spec.primary_path)}, source_metadata=meta)
                recordings = list(meta.recordings)
            except MedtronicParseError as exc:
                for comp in medtronic_comparators:
                    rows.append(
                        {
                            "vendor": "Medtronic",
                            "record_id": spec.record_id,
                            "run_index": "",
                            "comparator": comp,
                            "path": "",
                            "sfreq_hz": "",
                            "unit": "uV",
                            "gap_policy": "",
                            "status": "pending",
                            "error_message": "",
                            "source_file": str(spec.primary_path),
                            "ref_channels": "",
                            "ref_n_samples": 0,
                            "ref_note": str(exc),
                        }
                    )
                continue

            for idx, rec in enumerate(recordings):
                for comp in medtronic_comparators:
                    rows.append(
                        {
                            "vendor": "Medtronic",
                            "record_id": spec.record_id,
                            "run_index": idx,
                            "comparator": comp,
                            "path": "",
                            "sfreq_hz": meta.sampling_rate_hz or 250.0,
                            "unit": "uV",
                            "gap_policy": "",
                            "status": "pending",
                            "error_message": "",
                            "source_file": str(spec.primary_path),
                            "ref_channels": ";".join(rec.channels),
                            "ref_n_samples": rec.n_times,
                            "ref_note": rec.start_utc.isoformat(),
                        }
                    )

        elif spec.vendor == "PINS" and pins_comparators:
            for comp in pins_comparators:
                rows.append(
                    {
                        "vendor": "PINS",
                        "record_id": spec.record_id,
                        "run_index": "",
                        "comparator": comp,
                        "path": "",
                        "sfreq_hz": "",
                        "unit": "uV",
                        "gap_policy": "",
                        "status": "pending",
                        "error_message": "",
                        "source_file": str(spec.primary_path),
                        "ref_channels": "",
                        "ref_n_samples": "",
                        "ref_note": spec.task,
                    }
                )

    df = pd.DataFrame(rows)
    if output_path is not None:
        out_p = Path(output_path).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)
    return df


def _mask_to_spans_s(mask_1d: np.ndarray, sfreq_hz: float, start_idx: int) -> tuple[tuple[float, float], ...]:
    idx = np.flatnonzero(mask_1d)
    if idx.size == 0:
        return ()
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    stops = np.r_[idx[breaks], idx[-1]] + 1
    return tuple(
        (float((s - start_idx) / sfreq_hz), float((e - start_idx) / sfreq_hz))
        for s, e in zip(starts, stops)
    )


def _compare_markers(
    ref_onsets: tuple[float, ...],
    comp_onsets: tuple[float, ...],
) -> tuple[int, float]:
    count_diff = len(comp_onsets) - len(ref_onsets)
    if not ref_onsets or not comp_onsets:
        return count_diff, np.nan
    r = np.sort(np.asarray(ref_onsets, dtype=float))
    c = np.sort(np.asarray(comp_onsets, dtype=float))
    n = min(r.size, c.size)
    max_offset_ms = float(np.max(np.abs(c[:n] - r[:n])) * 1000.0)
    return count_diff, max_offset_ms


def _extract_gap_window_traces(
    *,
    vendor: str,
    record_id: str,
    ref_tool: str,
    comp_tool: str,
    ch_name: str,
    ref_sig: np.ndarray,
    comp_sig: np.ndarray,
    ref_gap: np.ndarray,
    comp_gap: np.ndarray,
    sfreq_hz: float,
    window_s: float,
) -> pd.DataFrame:
    n_common = min(ref_sig.size, comp_sig.size)
    win_samples = max(4, min(n_common, int(round(window_s * sfreq_hz))))
    union_gap = ref_gap[:n_common] | comp_gap[:n_common]
    gap_idx = np.flatnonzero(union_gap)
    if gap_idx.size > 0:
        # Prefer an interior gap past initial amplifier settling when available.
        min_interior = min(int(round(5.0 * sfreq_hz)), n_common // 4)
        interior = gap_idx[gap_idx >= min_interior]
        center = int(interior[0]) if interior.size > 0 else int(gap_idx[0])
    else:
        center = n_common // 2
    start = max(0, min(n_common - win_samples, center - win_samples // 2))
    stop = start + win_samples
    t_axis = np.arange(win_samples, dtype=float) / sfreq_hz

    r_slice = ref_sig[start:stop].astype(float)
    c_slice = comp_sig[start:stop].astype(float)
    valid = (~ref_gap[start:stop]) & (~comp_gap[start:stop]) & np.isfinite(r_slice) & np.isfinite(c_slice)
    resid = np.where(valid, c_slice - r_slice, np.nan)
    gap_spans = _mask_to_spans_s(union_gap[start:stop], sfreq_hz, start_idx=0)

    rows = [
        {
            "Vendor": vendor,
            "Record": record_id,
            "Comparator": comp_tool,
            "Channel": ch_name,
            "Layer": "Waveform (µV)",
            "Series": ref_tool,
            "Value": pd.Series(r_slice, index=t_axis),
            "GapSpans": gap_spans,
        },
        {
            "Vendor": vendor,
            "Record": record_id,
            "Comparator": comp_tool,
            "Channel": ch_name,
            "Layer": "Waveform (µV)",
            "Series": comp_tool,
            "Value": pd.Series(c_slice, index=t_axis),
            "GapSpans": gap_spans,
        },
        {
            "Vendor": vendor,
            "Record": record_id,
            "Comparator": comp_tool,
            "Channel": ch_name,
            "Layer": "Residual (µV)",
            "Series": f"{comp_tool} − Ref",
            "Value": pd.Series(resid, index=t_axis),
            "GapSpans": gap_spans,
        },
    ]
    return pd.DataFrame(rows)


def compare_imported_records(
    ref: ImportedRecord,
    comp: ImportedRecord,
    *,
    atol_uv: float = 1e-3,
    rtol: float = 1e-4,
    sfreq_atol_hz: float = 1e-4,
    scale_rtol: float = 1e-3,
    channel_map: Mapping[str, str] | None = None,
    extract_window: bool = False,
    window_s: float = 2.0,
) -> ImportComparisonResult:
    """Compare one reference ``ImportedRecord`` against one comparator ``ImportedRecord``."""
    vendor = ref.vendor
    record_id = ref.record_id
    comparator = comp.tool

    if ref.status != "ok" or comp.status != "ok":
        if ref.status == "unsupported" and comp.status == "unsupported":
            pair_status = "both_unsupported"
        elif ref.status == "unsupported":
            pair_status = "unsupported_in_ref"
        elif comp.status == "unsupported":
            pair_status = "unsupported_in_comp"
        else:
            pair_status = "error"
        rec_summary = {
            "Vendor": vendor,
            "Record": record_id,
            "Comparator": comparator,
            "Status": pair_status,
            "RefStatus": ref.status,
            "CompStatus": comp.status,
            "NChannelsRef": len(ref.ch_names),
            "NChannelsComp": len(comp.ch_names),
            "NMatchedChannels": 0,
            "ChannelMatch": False,
            "SfreqRefHz": ref.sfreq_hz,
            "SfreqCompHz": comp.sfreq_hz,
            "SfreqDiffHz": np.nan,
            "SfreqMatch": False,
            "NSamplesRef": 0 if ref.data_uv is None else int(ref.data_uv.shape[1]),
            "NSamplesComp": 0 if comp.data_uv is None else int(comp.data_uv.shape[1]),
            "NSamplesDiff": np.nan,
            "SampleCountMatch": False,
            "UnitMatch": False,
            "PolarityMatch": False,
            "ScaleRatioMedian": np.nan,
            "GapPolicyRef": ref.gap_policy,
            "GapPolicyComp": comp.gap_policy,
            "GapSamplesRef": np.nan,
            "GapSamplesComp": np.nan,
            "GapSamplesDiff": np.nan,
            "GapIoU": np.nan,
            "GapDice": np.nan,
            "PacketLossMatch": False,
            "ValidOverlapPct": np.nan,
            "MaxAbsErrUv": np.nan,
            "RmseUv": np.nan,
            "OneMinusR": np.nan,
            "ValidSeqCountDiff": np.nan,
            "ValidSeqMaxAbsErrUv": np.nan,
            "ValidSeqRmseUv": np.nan,
            "ValidSeqOneMinusR": np.nan,
            "ValidSeqPass": False,
            "MarkerCountDiff": np.nan,
            "MarkerMaxOffsetMs": np.nan,
            "PassWaveform": False,
            "PassContract": False,
            "Note": ref.error_message or comp.error_message or "",
        }
        return ImportComparisonResult(
            record_summary=rec_summary,
            channel_metrics=pd.DataFrame(),
            window_traces=None,
        )

    assert ref.data_uv is not None and comp.data_uv is not None
    assert ref.sfreq_hz is not None and comp.sfreq_hz is not None

    ref_mask = (
        ref.gap_mask
        if ref.gap_mask is not None
        else ~np.isfinite(ref.data_uv)
    )
    comp_mask = (
        comp.gap_mask
        if comp.gap_mask is not None
        else ~np.isfinite(comp.data_uv)
    )

    ref_keys = {
        normalize_channel_key(ch, vendor): (idx, ch)
        for idx, ch in enumerate(ref.ch_names)
    }
    comp_keys: dict[str, tuple[int, str]] = {}
    for idx, ch in enumerate(comp.ch_names):
        mapped = channel_map.get(ch, ch) if channel_map is not None else ch
        comp_keys[normalize_channel_key(mapped, vendor)] = (idx, ch)

    matched_keys = [k for k in ref_keys if k in comp_keys]
    channel_match = (
        len(matched_keys) == len(ref_keys) == len(comp_keys) and len(matched_keys) > 0
    )

    sfreq_diff_hz = float(abs(comp.sfreq_hz - ref.sfreq_hz))
    sfreq_match = bool(sfreq_diff_hz <= sfreq_atol_hz)

    n_ref = int(ref.data_uv.shape[1])
    n_comp = int(comp.data_uv.shape[1])
    n_diff = n_comp - n_ref
    sample_count_match = n_diff == 0
    n_common = min(n_ref, n_comp)

    marker_count_diff, marker_max_offset_ms = _compare_markers(
        ref.marker_onsets_s, comp.marker_onsets_s
    )

    ch_rows: list[dict[str, Any]] = []
    trace_candidate: tuple[int, str, int, int] | None = None

    for key in matched_keys:
        r_idx, r_name = ref_keys[key]
        c_idx, c_name = comp_keys[key]
        r_sig = ref.data_uv[r_idx, :n_common]
        c_sig = comp.data_uv[c_idx, :n_common]
        r_gap = ref_mask[r_idx, :n_common]
        c_gap = comp_mask[c_idx, :n_common]

        gap_ref_n = int(ref_mask[r_idx].sum())
        gap_comp_n = int(comp_mask[c_idx].sum())
        gap_inter = int((r_gap & c_gap).sum())
        gap_union = int((r_gap | c_gap).sum())
        if gap_union == 0:
            gap_iou = 1.0 if sample_count_match else 0.0
            gap_dice = 1.0 if sample_count_match else 0.0
        else:
            gap_iou = float(gap_inter / gap_union)
            denom = int(r_gap.sum()) + int(c_gap.sum())
            gap_dice = float((2.0 * gap_inter) / denom) if denom > 0 else 0.0

        valid = (~r_gap) & (~c_gap) & np.isfinite(r_sig) & np.isfinite(c_sig)
        n_valid_ref = int((~ref_mask[r_idx]).sum())
        n_valid_overlap = int(valid.sum())
        valid_overlap_pct = (
            100.0 * n_valid_overlap / n_valid_ref if n_valid_ref > 0 else 0.0
        )

        if n_valid_overlap > 0:
            r_v = r_sig[valid]
            c_v = c_sig[valid]
            diff = c_v - r_v
            max_abs_err = float(np.max(np.abs(diff)))
            rmse = float(np.sqrt(np.mean(diff**2)))
            median_abs_err = float(np.median(np.abs(diff)))
            ba_bias = float(np.mean(diff))
            ba_loa = (
                float(1.96 * np.std(diff, ddof=1)) if n_valid_overlap >= 2 else 0.0
            )

            r_centered = r_v - np.mean(r_v)
            c_centered = c_v - np.mean(c_v)
            r_energy = float(np.dot(r_centered, r_centered))
            c_energy = float(np.dot(c_centered, c_centered))
            if r_energy > 0.0:
                slope = float(np.dot(r_centered, c_centered) / r_energy)
                scale_ratio = float(abs(slope))
                polarity_sign = 1.0 if slope >= 0.0 else -1.0
                if c_energy > 0.0:
                    pearson_r = float(
                        np.clip(
                            np.dot(r_centered, c_centered)
                            / np.sqrt(r_energy * c_energy),
                            -1.0,
                            1.0,
                        )
                    )
                    one_minus_r = float(max(0.0, 1.0 - pearson_r))
                else:
                    pearson_r = np.nan
                    one_minus_r = np.nan
            else:
                if max_abs_err <= atol_uv:
                    scale_ratio = 1.0
                    polarity_sign = 1.0
                    pearson_r = 1.0
                    one_minus_r = 0.0
                else:
                    scale_ratio = np.nan
                    polarity_sign = np.nan
                    pearson_r = np.nan
                    one_minus_r = np.nan

            unit_match = bool(
                np.isfinite(scale_ratio)
                and abs(scale_ratio - 1.0) <= scale_rtol
                and polarity_sign > 0.0
            )
            pass_waveform = bool(np.allclose(c_v, r_v, atol=atol_uv, rtol=rtol))
        else:
            max_abs_err = np.nan
            rmse = np.nan
            median_abs_err = np.nan
            ba_bias = np.nan
            ba_loa = np.nan
            scale_ratio = np.nan
            polarity_sign = np.nan
            pearson_r = np.nan
            one_minus_r = np.nan
            unit_match = False
            pass_waveform = False

        packet_loss_match = bool(
            sample_count_match
            and gap_ref_n == gap_comp_n
            and np.isfinite(gap_iou)
            and gap_iou == 1.0
        )

        # Conditional de-gapped valid-sequence comparison to separate packet-loss
        # filling policy differences (e.g., zero-fill vs concat) from decoding error.
        if packet_loss_match:
            valid_seq_count_diff = 0
            valid_seq_max_abs_err = max_abs_err
            valid_seq_rmse = rmse
            valid_seq_one_minus_r = one_minus_r
            valid_seq_pass = pass_waveform
        else:
            r_full = ref.data_uv[r_idx]
            c_full = comp.data_uv[c_idx]
            r_seq = r_full[(~ref_mask[r_idx]) & np.isfinite(r_full)]
            c_seq = c_full[(~comp_mask[c_idx]) & np.isfinite(c_full)]
            valid_seq_count_diff = int(c_seq.size - r_seq.size)
            m_seq = min(r_seq.size, c_seq.size)
            if m_seq > 0:
                rs = r_seq[:m_seq]
                cs = c_seq[:m_seq]
                s_diff = cs - rs
                valid_seq_max_abs_err = float(np.max(np.abs(s_diff)))
                valid_seq_rmse = float(np.sqrt(np.mean(s_diff**2)))
                rs_c = rs - np.mean(rs)
                cs_c = cs - np.mean(cs)
                r_en = float(np.dot(rs_c, rs_c))
                c_en = float(np.dot(cs_c, cs_c))
                if r_en > 0.0 and c_en > 0.0:
                    s_r = float(np.clip(np.dot(rs_c, cs_c) / np.sqrt(r_en * c_en), -1.0, 1.0))
                    valid_seq_one_minus_r = float(max(0.0, 1.0 - s_r))
                elif r_en == 0.0 and valid_seq_max_abs_err <= atol_uv:
                    valid_seq_one_minus_r = 0.0
                else:
                    valid_seq_one_minus_r = np.nan
                valid_seq_pass = bool(
                    valid_seq_count_diff == 0
                    and np.allclose(cs, rs, atol=atol_uv, rtol=rtol)
                )
            else:
                valid_seq_max_abs_err = np.nan
                valid_seq_rmse = np.nan
                valid_seq_one_minus_r = np.nan
                valid_seq_pass = False

        ch_rows.append(
            {
                "Vendor": vendor,
                "Record": record_id,
                "Comparator": comparator,
                "Channel": key,
                "RefChannel": r_name,
                "CompChannel": c_name,
                "Status": "ok",
                "ChannelMatch": channel_match,
                "SfreqDiffHz": sfreq_diff_hz,
                "NSamplesRef": n_ref,
                "NSamplesComp": n_comp,
                "NSamplesDiff": n_diff,
                "UnitMatch": unit_match,
                "ScaleRatio": scale_ratio,
                "PolaritySign": polarity_sign,
                "GapPolicyRef": ref.gap_policy,
                "GapPolicyComp": comp.gap_policy,
                "GapSamplesRef": gap_ref_n,
                "GapSamplesComp": gap_comp_n,
                "GapSamplesDiff": gap_comp_n - gap_ref_n,
                "GapIoU": gap_iou,
                "GapDice": gap_dice,
                "PacketLossMatch": packet_loss_match,
                "ValidOverlapSamples": n_valid_overlap,
                "ValidOverlapPct": valid_overlap_pct,
                "MaxAbsErrUv": max_abs_err,
                "RmseUv": rmse,
                "MedianAbsErrUv": median_abs_err,
                "PearsonR": pearson_r,
                "OneMinusR": one_minus_r,
                "BlandAltmanBiasUv": ba_bias,
                "BlandAltmanLoaUv": ba_loa,
                "ValidSeqCountDiff": valid_seq_count_diff,
                "ValidSeqMaxAbsErrUv": valid_seq_max_abs_err,
                "ValidSeqRmseUv": valid_seq_rmse,
                "ValidSeqOneMinusR": valid_seq_one_minus_r,
                "ValidSeqPass": valid_seq_pass,
                "MarkerCountDiff": marker_count_diff,
                "MarkerMaxOffsetMs": marker_max_offset_ms,
                "PassWaveform": pass_waveform,
            }
        )

        if extract_window:
            score = int(gap_union > 0)
            if trace_candidate is None or score > trace_candidate[0]:
                trace_candidate = (score, key, r_idx, c_idx)

    channel_df = pd.DataFrame(ch_rows)

    if not channel_df.empty:
        unit_match_rec = bool(channel_df["UnitMatch"].all())
        polarity_match_rec = bool((channel_df["PolaritySign"] > 0).all())
        packet_loss_match_rec = bool(channel_df["PacketLossMatch"].all())
        pass_waveform_rec = bool(channel_df["PassWaveform"].all())
        scale_med = float(channel_df["ScaleRatio"].median())
        gap_ref_mean = float(channel_df["GapSamplesRef"].mean())
        gap_comp_mean = float(channel_df["GapSamplesComp"].mean())
        gap_diff_mean = float(channel_df["GapSamplesDiff"].mean())
        gap_iou_min = float(channel_df["GapIoU"].min())
        gap_dice_min = float(channel_df["GapDice"].min())
        valid_overlap_min = float(channel_df["ValidOverlapPct"].min())
        max_abs_err_rec = float(channel_df["MaxAbsErrUv"].max())
        rmse_rec = float(channel_df["RmseUv"].max())
        one_minus_r_rec = float(channel_df["OneMinusR"].max())
        valid_seq_count_diff_rec = float(channel_df["ValidSeqCountDiff"].abs().max())
        valid_seq_max_err_rec = float(channel_df["ValidSeqMaxAbsErrUv"].max())
        valid_seq_rmse_rec = float(channel_df["ValidSeqRmseUv"].max())
        valid_seq_one_minus_r_rec = float(channel_df["ValidSeqOneMinusR"].max())
        valid_seq_pass_rec = bool(channel_df["ValidSeqPass"].all())
    else:
        unit_match_rec = False
        polarity_match_rec = False
        packet_loss_match_rec = False
        pass_waveform_rec = False
        scale_med = np.nan
        gap_ref_mean = np.nan
        gap_comp_mean = np.nan
        gap_diff_mean = np.nan
        gap_iou_min = np.nan
        gap_dice_min = np.nan
        valid_overlap_min = np.nan
        max_abs_err_rec = np.nan
        rmse_rec = np.nan
        one_minus_r_rec = np.nan
        valid_seq_count_diff_rec = np.nan
        valid_seq_max_err_rec = np.nan
        valid_seq_rmse_rec = np.nan
        valid_seq_one_minus_r_rec = np.nan
        valid_seq_pass_rec = False

    pass_contract = bool(
        channel_match
        and sfreq_match
        and sample_count_match
        and unit_match_rec
        and packet_loss_match_rec
        and pass_waveform_rec
    )

    rec_summary = {
        "Vendor": vendor,
        "Record": record_id,
        "Comparator": comparator,
        "Status": "ok",
        "RefStatus": ref.status,
        "CompStatus": comp.status,
        "NChannelsRef": len(ref.ch_names),
        "NChannelsComp": len(comp.ch_names),
        "NMatchedChannels": len(matched_keys),
        "ChannelMatch": channel_match,
        "SfreqRefHz": float(ref.sfreq_hz),
        "SfreqCompHz": float(comp.sfreq_hz),
        "SfreqDiffHz": sfreq_diff_hz,
        "SfreqMatch": sfreq_match,
        "NSamplesRef": n_ref,
        "NSamplesComp": n_comp,
        "NSamplesDiff": n_diff,
        "SampleCountMatch": sample_count_match,
        "UnitMatch": unit_match_rec,
        "PolarityMatch": polarity_match_rec,
        "ScaleRatioMedian": scale_med,
        "GapPolicyRef": ref.gap_policy,
        "GapPolicyComp": comp.gap_policy,
        "GapSamplesRef": gap_ref_mean,
        "GapSamplesComp": gap_comp_mean,
        "GapSamplesDiff": gap_diff_mean,
        "GapIoU": gap_iou_min,
        "GapDice": gap_dice_min,
        "PacketLossMatch": packet_loss_match_rec,
        "ValidOverlapPct": valid_overlap_min,
        "MaxAbsErrUv": max_abs_err_rec,
        "RmseUv": rmse_rec,
        "OneMinusR": one_minus_r_rec,
        "ValidSeqCountDiff": valid_seq_count_diff_rec,
        "ValidSeqMaxAbsErrUv": valid_seq_max_err_rec,
        "ValidSeqRmseUv": valid_seq_rmse_rec,
        "ValidSeqOneMinusR": valid_seq_one_minus_r_rec,
        "ValidSeqPass": valid_seq_pass_rec,
        "MarkerCountDiff": marker_count_diff,
        "MarkerMaxOffsetMs": marker_max_offset_ms,
        "PassWaveform": pass_waveform_rec,
        "PassContract": pass_contract,
        "Note": "",
    }

    traces_df: pd.DataFrame | None = None
    if extract_window and trace_candidate is not None and n_common > 0:
        _, ch_key, r_idx, c_idx = trace_candidate
        traces_df = _extract_gap_window_traces(
            vendor=vendor,
            record_id=record_id,
            ref_tool=ref.tool,
            comp_tool=comp.tool,
            ch_name=ch_key,
            ref_sig=ref.data_uv[r_idx],
            comp_sig=comp.data_uv[c_idx],
            ref_gap=ref_mask[r_idx],
            comp_gap=comp_mask[c_idx],
            sfreq_hz=float(ref.sfreq_hz),
            window_s=window_s,
        )

    return ImportComparisonResult(
        record_summary=rec_summary,
        channel_metrics=channel_df,
        window_traces=traces_df,
    )


def aggregate_contract_matrix_by_subject(
    contract_df: pd.DataFrame,
    *,
    vendor: str = "SceneRay",
) -> pd.DataFrame:
    """Collapse ``<subject>/<task>/<stem>`` rows of ``vendor`` into subject rows."""
    if contract_df.empty or "Record" not in contract_df.columns:
        return contract_df
    v_mask = contract_df["Vendor"] == vendor
    if not v_mask.any():
        return contract_df
    if not contract_df.loc[v_mask, "Record"].astype(str).str.contains("/").any():
        return contract_df
    non_v = contract_df[~v_mask]
    v_part = contract_df[v_mask].copy()
    v_part["Record"] = v_part["Record"].astype(str).str.split("/").str[0]
    agg_rows: list[dict[str, Any]] = []
    for (v_name, comp, subj, chk), grp in v_part.groupby(
        ["Vendor", "Comparator", "Record", "Check"], sort=False, observed=True
    ):
        vals = pd.to_numeric(grp["Value"], errors="coerce").to_numpy(dtype=float)
        ok_vals = vals[np.isfinite(vals) & (vals > 0.0)]
        if ok_vals.size == 0:
            score, lbl = 0.0, "N/A"
        else:
            n_pass = int(np.sum(ok_vals == 3.0))
            n_tot = int(ok_vals.size)
            if n_pass == n_tot:
                score = 3.0
            elif n_pass > 0 or np.any(ok_vals == 2.0):
                score = 2.0
            else:
                score = 1.0
            lbl = f"{n_pass}/{n_tot}"
        agg_rows.append(
            {
                "Vendor": v_name,
                "Comparator": comp,
                "Record": subj,
                "Check": chk,
                "Value": score,
                "Label": lbl,
            }
        )
    return pd.concat([non_v, pd.DataFrame(agg_rows)], ignore_index=True)


def build_contract_matrix_frame(
    record_df: pd.DataFrame,
    *,
    mode: str = "summary",
    aggregate_sceneray_by: str | None = None,
) -> pd.DataFrame:
    """Build tidy contract-check tables for ``plot_import_contract_matrix``.

    Modes:
      - ``"summary"``: pass fraction (0..1) and ``"k/n"`` label per
        ``(Vendor, Comparator, Check)``.
      - ``"record"``: discrete status code per ``(Vendor, Comparator, Record, Check)``
        where ``3 = Pass``, ``2 = Policy diff``, ``1 = Fail``, ``0 = Unsupported / N/A``.
        Set ``aggregate_sceneray_by="subject"`` to collapse the 61 SceneRay
        recordings into 15 subject rows (``sub-001``–``sub-015``) with ``"k/n"`` labels.
    """
    check_col_map: dict[str, str] = {
        "Channels": "ChannelMatch",
        "Sampling rate": "SfreqMatch",
        "Sample count": "SampleCountMatch",
        "Unit / scale": "UnitMatch",
        "Packet loss": "PacketLossMatch",
        "Waveform": "PassWaveform",
    }
    if record_df.empty:
        return pd.DataFrame(
            columns=["Vendor", "Comparator", "Record", "Check", "Value", "Label"]
        )

    if mode == "record":
        rows: list[dict[str, Any]] = []
        for _, row in record_df.iterrows():
            status = str(row["Status"])
            valid_seq_ok = bool(row.get("ValidSeqPass", False))
            for check_name, col in check_col_map.items():
                if status != "ok":
                    val = 0.0
                    label = "N/A" if "unsupported" in status else "Err"
                elif bool(row[col]):
                    val = 3.0
                    label = "Pass"
                elif check_name in {"Packet loss", "Sample count", "Waveform"} and valid_seq_ok:
                    val = 2.0
                    label = "Policy"
                elif (
                    check_name == "Packet loss"
                    and pd.notna(row.get("ValidOverlapPct"))
                    and float(row["ValidOverlapPct"]) >= 99.0
                ):
                    val = 2.0
                    label = "Policy"
                else:
                    val = 1.0
                    label = "Fail"
                rows.append(
                    {
                        "Vendor": row["Vendor"],
                        "Comparator": row["Comparator"],
                        "Record": row["Record"],
                        "Check": check_name,
                        "Value": val,
                        "Label": label,
                    }
                )
        out_df = pd.DataFrame(rows)
        if aggregate_sceneray_by == "subject" and not out_df.empty:
            out_df = aggregate_contract_matrix_by_subject(out_df, vendor="SceneRay")
        return out_df

    if mode == "summary":
        rows = []
        grouped = record_df.groupby(["Vendor", "Comparator"], sort=False, observed=True)
        for (vendor, comparator), grp in grouped:
            ok_grp = grp[grp["Status"] == "ok"]
            n_ok = len(ok_grp)
            for check_name, col in check_col_map.items():
                if n_ok == 0:
                    rows.append(
                        {
                            "Vendor": vendor,
                            "Comparator": comparator,
                            "Check": check_name,
                            "Value": np.nan,
                            "Label": "0/0",
                        }
                    )
                else:
                    n_pass = int(ok_grp[col].astype(bool).sum())
                    rows.append(
                        {
                            "Vendor": vendor,
                            "Comparator": comparator,
                            "Check": check_name,
                            "Value": float(n_pass / n_ok),
                            "Label": f"{n_pass}/{n_ok}",
                        }
                    )
        return pd.DataFrame(rows)

    raise ValueError(f"Unsupported mode {mode!r}. Expected 'summary' or 'record'.")


def summarize_import_benchmark(
    channel_df: pd.DataFrame,
    record_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute vendor-by-comparator descriptive statistics for manuscript reporting."""
    if record_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    grouped = record_df.groupby(["Vendor", "Comparator"], sort=False, observed=True)
    for (vendor, comparator), rec_grp in grouped:
        ok_rec = rec_grp[rec_grp["Status"] == "ok"]
        n_total = len(rec_grp)
        n_ok = len(ok_rec)
        n_unsupported = int(rec_grp["Status"].astype(str).str.contains("unsupported").sum())

        ch_sub = (
            channel_df[
                (channel_df["Vendor"] == vendor)
                & (channel_df["Comparator"] == comparator)
                & (channel_df["Status"] == "ok")
            ]
            if not channel_df.empty
            else pd.DataFrame()
        )

        def _rate(col: str) -> float:
            return float(100.0 * ok_rec[col].astype(bool).mean()) if n_ok else np.nan

        def _q(col: str, q: float) -> float:
            if ch_sub.empty or col not in ch_sub.columns:
                return np.nan
            vals = pd.to_numeric(ch_sub[col], errors="coerce").dropna()
            return float(vals.quantile(q)) if not vals.empty else np.nan

        def _max(col: str) -> float:
            if ch_sub.empty or col not in ch_sub.columns:
                return np.nan
            vals = pd.to_numeric(ch_sub[col], errors="coerce").dropna()
            return float(vals.max()) if not vals.empty else np.nan

        def _min(col: str) -> float:
            if ch_sub.empty or col not in ch_sub.columns:
                return np.nan
            vals = pd.to_numeric(ch_sub[col], errors="coerce").dropna()
            return float(vals.min()) if not vals.empty else np.nan

        rows.append(
            {
                "Vendor": vendor,
                "Comparator": comparator,
                "NRecordsTotal": n_total,
                "NRecordsCompared": n_ok,
                "NRecordsUnsupported": n_unsupported,
                "NChannelsMatched": len(ch_sub),
                "ContractPassPct": _rate("PassContract"),
                "ChannelMatchPct": _rate("ChannelMatch"),
                "SfreqMatchPct": _rate("SfreqMatch"),
                "SampleCountMatchPct": _rate("SampleCountMatch"),
                "UnitMatchPct": _rate("UnitMatch"),
                "PacketLossMatchPct": _rate("PacketLossMatch"),
                "WaveformPassPct": _rate("PassWaveform"),
                "MaxAbsErrUv_Median": _q("MaxAbsErrUv", 0.5),
                "MaxAbsErrUv_IQR": _q("MaxAbsErrUv", 0.75) - _q("MaxAbsErrUv", 0.25),
                "MaxAbsErrUv_Max": _max("MaxAbsErrUv"),
                "RmseUv_Median": _q("RmseUv", 0.5),
                "RmseUv_Max": _max("RmseUv"),
                "OneMinusR_Max": _max("OneMinusR"),
                "ValidSeqPassPct": _rate("ValidSeqPass"),
                "ValidSeqMaxAbsErrUv_Max": _max("ValidSeqMaxAbsErrUv"),
                "ScaleRatio_Median": _q("ScaleRatio", 0.5),
                "GapIoU_Median": _q("GapIoU", 0.5),
                "GapIoU_Min": _min("GapIoU"),
                "ValidOverlapPct_Min": _min("ValidOverlapPct"),
            }
        )

    return pd.DataFrame(rows)


def evaluate_import_benchmark(
    pairs: Sequence[tuple[ImportedRecord, ImportedRecord]],
    *,
    atol_uv: float = 1e-3,
    rtol: float = 1e-4,
    sfreq_atol_hz: float = 1e-4,
    scale_rtol: float = 1e-3,
    channel_maps: Mapping[tuple[str, str], Mapping[str, str]] | None = None,
    extract_window: bool = False,
    window_s: float = 2.0,
) -> ImportBenchmarkBundle:
    """Evaluate all ``(reference, comparator)`` pairs and build summary tables."""
    rec_rows: list[dict[str, Any]] = []
    ch_frames: list[pd.DataFrame] = []
    trace_frames: list[pd.DataFrame] = []

    for ref, comp in pairs:
        ch_map = (
            channel_maps.get((ref.vendor, comp.tool))
            if channel_maps is not None
            else None
        )
        res = compare_imported_records(
            ref,
            comp,
            atol_uv=atol_uv,
            rtol=rtol,
            sfreq_atol_hz=sfreq_atol_hz,
            scale_rtol=scale_rtol,
            channel_map=ch_map,
            extract_window=extract_window,
            window_s=window_s,
        )
        rec_rows.append(res.record_summary)
        if not res.channel_metrics.empty:
            ch_frames.append(res.channel_metrics)
        if res.window_traces is not None and not res.window_traces.empty:
            trace_frames.append(res.window_traces)

    record_df = pd.DataFrame(rec_rows)
    channel_df = pd.concat(ch_frames, ignore_index=True) if ch_frames else pd.DataFrame()
    trace_df = pd.concat(trace_frames, ignore_index=True) if trace_frames else pd.DataFrame()
    summary_df = summarize_import_benchmark(channel_df, record_df)
    contract_summary_df = build_contract_matrix_frame(record_df, mode="summary")
    contract_record_df = build_contract_matrix_frame(record_df, mode="record")

    return ImportBenchmarkBundle(
        record_df=record_df,
        channel_df=channel_df,
        summary_df=summary_df,
        contract_summary_df=contract_summary_df,
        contract_record_df=contract_record_df,
        trace_df=trace_df,
    )


def run_sceneray_uv_vs_reorg(
    demo_root: str | Path = DEFAULT_DEMO_ROOT,
    *,
    atol_uv: float = 1e-3,
    rtol: float = 1e-4,
    extract_window: bool = True,
    window_s: float = 2.0,
    max_records: int | None = None,
) -> ImportBenchmarkBundle:
    """Run native LFP-TensorPipe comparison of SceneRay ``_uv.csv`` vs ``_uv_reorg.csv``."""
    specs = [
        spec
        for spec in discover_demo_records(demo_root)
        if spec.vendor == "SceneRay"
    ]
    if max_records is not None:
        specs = specs[:max_records]

    pairs: list[tuple[ImportedRecord, ImportedRecord]] = []
    for spec in specs:
        ref = load_lfptensorpipe_record(spec, variant="primary", tool_name="LFP-TensorPipe")
        comp = load_lfptensorpipe_record(spec, variant="reorg", tool_name="uv_reorg")
        pairs.append((ref, comp))

    return evaluate_import_benchmark(
        pairs,
        atol_uv=atol_uv,
        rtol=rtol,
        extract_window=extract_window,
        window_s=window_s,
    )


def _base_record_id(record_id: str) -> str:
    return record_id.split("#run", 1)[0]


def run_import_benchmark(
    demo_root: str | Path = DEFAULT_DEMO_ROOT,
    *,
    external_manifest: str | Path | None = None,
    output_dir: str | Path | None = None,
    include_vendors: Sequence[str] = VENDOR_ORDER,
    atol_uv: float = 1e-3,
    rtol: float = 1e-4,
    sfreq_atol_hz: float = 1e-4,
    scale_rtol: float = 1e-3,
    extract_window: bool = True,
    window_s: float = 2.0,
    max_sceneray_records: int | None = None,
    render_figures: bool = True,
    fig_format: str = ".pdf",
) -> ImportBenchmarkBundle:
    """Orchestrate the three-vendor Layer 3 import benchmark end-to-end.

    Combines native SceneRay ``_uv.csv`` vs ``_uv_reorg.csv`` comparisons with
    external Medtronic and PINS comparator exports loaded via ``external_manifest``
    (skipping rows marked ``status="pending"``). Parses each Medtronic JSON once
    and slices requested ``run_index`` segments via ``select_medtronic_recording``.
    When ``output_dir`` is provided, writes all CSV/XLSX/PKL tables and figures.
    """
    selected_vendors = {v.strip().lower() for v in include_vendors}
    specs = [
        spec
        for spec in discover_demo_records(demo_root)
        if spec.vendor.strip().lower() in selected_vendors
    ]
    external_records = (
        load_external_manifest(external_manifest)
        if external_manifest is not None
        else {}
    )

    # Index non-pending external records by (vendor, base_record_id)
    ext_by_base: dict[tuple[str, str], list[ImportedRecord]] = {}
    for (vendor, _rec_id, _comp), rec in external_records.items():
        if rec.status == "pending":
            continue
        ext_by_base.setdefault((vendor, _base_record_id(rec.record_id)), []).append(rec)

    pairs: list[tuple[ImportedRecord, ImportedRecord]] = []
    sr_count = 0

    for spec in specs:
        v_low = spec.vendor.strip().lower()
        if v_low == "sceneray":
            if max_sceneray_records is not None and sr_count >= max_sceneray_records:
                continue
            ref = load_lfptensorpipe_record(spec, variant="primary", tool_name="LFP-TensorPipe")
            comp = load_lfptensorpipe_record(spec, variant="reorg", tool_name="uv_reorg")
            pairs.append((ref, comp))
            sr_count += 1
            continue

        matched_ext = ext_by_base.get((spec.vendor, spec.record_id), [])
        if v_low == "pins":
            ref_pins = load_lfptensorpipe_record(spec, variant="primary", tool_name="LFP-TensorPipe")
            pairs.append((ref_pins, load_pins_sidecar_record(spec, tool_name="vendor_sidecar")))
            for comp_rec in matched_ext:
                pairs.append((ref_pins, comp_rec))
            continue

        if not matched_ext:
            continue

        if v_low == "medtronic":
            meta = SourceMetadata()
            parse_err: MedtronicParseError | None = None
            raw_full: Any = None
            try:
                raw_full, _ = parse_medtronic(
                    {"file_path": str(spec.primary_path)}, source_metadata=meta
                )
            except MedtronicParseError as exc:
                parse_err = exc

            ref_cache: dict[int | None, ImportedRecord] = {}
            for comp_rec in matched_ext:
                r_idx = comp_rec.run_index
                if r_idx not in ref_cache:
                    rec_id = (
                        f"{spec.record_id}#run{r_idx}"
                        if r_idx is not None
                        else spec.record_id
                    )
                    if parse_err is not None:
                        is_unsup = "BrainSenseTimeDomain" in parse_err.message
                        ref_cache[r_idx] = ImportedRecord(
                            vendor=spec.vendor,
                            record_id=rec_id,
                            tool="LFP-TensorPipe",
                            status="unsupported" if is_unsup else "error",
                            error_message=str(parse_err),
                            run_index=r_idx,
                        )
                    elif r_idx is not None:
                        if r_idx < 0 or r_idx >= len(meta.recordings):
                            raise IndexError(
                                f"run_index={r_idx} out of bounds for {spec.record_id} "
                                f"({len(meta.recordings)} recordings)."
                            )
                        seg_raw = select_medtronic_recording(
                            raw_full, meta.recordings[r_idx]
                        )
                        ref_cache[r_idx] = _raw_to_imported_record(
                            seg_raw,
                            vendor=spec.vendor,
                            record_id=rec_id,
                            tool="LFP-TensorPipe",
                            run_index=r_idx,
                        )
                    else:
                        ref_cache[r_idx] = _raw_to_imported_record(
                            raw_full,
                            vendor=spec.vendor,
                            record_id=rec_id,
                            tool="LFP-TensorPipe",
                        )
                pairs.append((ref_cache[r_idx], comp_rec))
            continue

    bundle = evaluate_import_benchmark(
        pairs,
        atol_uv=atol_uv,
        rtol=rtol,
        sfreq_atol_hz=sfreq_atol_hz,
        scale_rtol=scale_rtol,
        extract_window=extract_window,
        window_s=window_s,
    )

    if output_dir is not None:
        out_path = Path(output_dir).expanduser().resolve()
        export_import_benchmark(bundle, out_path / "tables")
        if render_figures and not bundle.record_df.empty:
            from paper.pd.validation.import_viz import plot_import_validation_suite

            plot_import_validation_suite(
                bundle,
                out_path / "figures",
                fig_format=fig_format,
                atol_uv=atol_uv,
            )

    return bundle


def export_import_benchmark(
    bundle: ImportBenchmarkBundle,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Export benchmark tables to CSV, multi-sheet XLSX, and optional trace pickle."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    csv_targets = {
        "summary_csv": ("summary_by_vendor_comparator.csv", bundle.summary_df),
        "record_csv": ("record_metrics.csv", bundle.record_df),
        "channel_csv": ("channel_metrics.csv", bundle.channel_df),
        "contract_summary_csv": ("contract_matrix_summary.csv", bundle.contract_summary_df),
        "contract_record_csv": ("contract_matrix_record.csv", bundle.contract_record_df),
    }
    for key, (filename, frame) in csv_targets.items():
        target = out_dir / filename
        frame.to_csv(target, index=False)
        written[key] = target

    xlsx_path = out_dir / "import_validation_tables.xlsx"
    with pd.ExcelWriter(xlsx_path) as writer:
        bundle.summary_df.to_excel(writer, sheet_name="Summary", index=False)
        bundle.record_df.to_excel(writer, sheet_name="Records", index=False)
        bundle.channel_df.to_excel(writer, sheet_name="Channels", index=False)
        bundle.contract_summary_df.to_excel(
            writer, sheet_name="ContractSummary", index=False
        )
    written["xlsx"] = xlsx_path

    if not bundle.trace_df.empty:
        trace_pkl = out_dir / "representative_traces.pkl"
        bundle.trace_df.to_pickle(trace_pkl)
        written["trace_pkl"] = trace_pkl

    return written
