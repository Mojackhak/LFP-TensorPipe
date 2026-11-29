"""Persistent per-channel results for Preprocess spectral QC plots."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

from lfptensorpipe.app.shared.atomic_outputs import AtomicOutputSet, remove_output_path
from lfptensorpipe.app.shared.generation_lineage import accepted_result_generation_id
from lfptensorpipe.app.shared.runlog_store import read_run_log
from lfptensorpipe.preproc.spectral_qc import compute_spectral_qc


_MAX_SNAPSHOTS = {"psd": 3, "tfr": 2}
_TFR_MAX_BYTES = 2 * 1024**3
_TFR_LIMIT_NOTICE = "Spectral snapshot not saved: TFR storage limit reached."
_SNAPSHOT_NAME = re.compile(r"[0-9a-f]{64}")
_CHANNEL_FILE = re.compile(r"ch-\d+\.npz")
_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile)


def _fif_state(path: Path) -> list:
    state = path.stat()
    return [path.name, state.st_size, state.st_mtime_ns]


def spectral_qc_source_state(
    raw_path: Path, split_paths: tuple[Path, ...] = ()
) -> dict:
    """Identify the source FIF files and their accepted generation, when recorded."""
    try:
        log = read_run_log(raw_path.with_name("lfptensorpipe_log.json"))
    except (OSError, ValueError):
        # Spectral QC also supports saved FIFs without a readable step log.
        log = None
    return {
        "generation": accepted_result_generation_id(log),
        "files": [_fif_state(path) for path in (raw_path, *split_paths)],
    }


def _read_axes(path: Path, identity: dict, mode: str) -> dict | None:
    try:
        if json.loads((path / "metadata.json").read_text(encoding="utf-8")) != identity:
            return None
        with np.load(path / "axes.npz", allow_pickle=False) as axes:
            frequencies = axes["frequencies"]
            density = axes["density"].item()
            times = axes["times"] if mode == "tfr" else None
            time_step = axes["time_step_s"].item() if mode == "tfr" else None
    except _READ_ERRORS:
        return None

    if frequencies.ndim != 1 or frequencies.dtype.kind != "f" or not frequencies.size:
        return None
    if not isinstance(density, bool):
        return None
    if times is not None and (
        frequencies.size < 2
        or times.ndim != 1
        or times.dtype.kind != "f"
        or not times.size
        or not isinstance(time_step, float)
        or not np.isfinite(time_step)
        or time_step <= 0
    ):
        return None
    return dict(
        frequencies=frequencies, density=density, times=times, time_step_s=time_step
    )


def _read_channel(path: Path, shape: tuple[int, ...]) -> tuple | None:
    try:
        with np.load(path, allow_pickle=False) as channel:
            power = channel["power"]
            dropped = json.loads(channel["dropped"].item())
    except _READ_ERRORS:
        return None
    if (
        power.shape != shape
        or power.dtype != np.float64
        or not isinstance(dropped, list)
    ):
        return None
    return power, dropped


def _snapshot_paths(root: Path) -> list[Path]:
    return [
        path
        for path in root.iterdir()
        if _SNAPSHOT_NAME.fullmatch(path.name)
        and not path.is_symlink()
        and path.is_dir()
    ]


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _snapshot_size(path: Path) -> int:
    try:
        return sum(
            _file_size(file)
            for file in path.iterdir()
            if file.name in {"metadata.json", "axes.npz"}
            or _CHANNEL_FILE.fullmatch(file.name)
        )
    except FileNotFoundError:
        return 0


def _creation_time(path: Path) -> int:
    # The metadata file is written once when the snapshot is created.
    try:
        return (path / "metadata.json").stat().st_mtime_ns
    except FileNotFoundError:
        return 0


def _prune_snapshots(root: Path, mode: str) -> None:
    paths = sorted(
        _snapshot_paths(root), key=lambda path: (_creation_time(path), path.name)
    )
    sizes = {path: _snapshot_size(path) for path in paths} if mode == "tfr" else {}
    total = sum(sizes.values())
    while len(paths) > _MAX_SNAPSHOTS[mode] or total > _TFR_MAX_BYTES:
        oldest = paths.pop(0)
        remove_output_path(oldest, directory=True)
        total -= sizes.get(oldest, 0)


def _save_snapshot(path, identity, mode, result, rows, *, extend, require_current):
    if path.is_symlink() or path.is_file():
        raise OSError(f"Invalid spectral snapshot directory: {path}")
    if extend and any(target.is_symlink() for target in rows):
        raise OSError(f"Linked channel files in spectral snapshot: {path}")
    if (
        mode == "tfr"
        and sum(power.nbytes for power, _ in rows.values()) > _TFR_MAX_BYTES
    ):
        require_current()
        return _TFR_LIMIT_NOTICE

    new_snapshot = not path.is_dir()
    extend = extend and not new_snapshot
    targets = list(rows) if extend else [path]
    with AtomicOutputSet(
        targets, directory_targets=() if extend else targets
    ) as outputs:
        if not extend:
            directory = outputs.staged_path(path)
            directory.mkdir()
            axes = dict(frequencies=result["frequencies"], density=result["density"])
            if mode == "tfr":
                axes.update(times=result["times"], time_step_s=result["time_step_s"])
            np.savez(directory / "axes.npz", **axes)
            metadata = directory / "metadata.json"
            metadata.write_text(json.dumps(identity, sort_keys=True), encoding="utf-8")
            if not new_snapshot and (created := _creation_time(path)):
                os.utime(metadata, ns=(created, created))

        added_bytes = 0
        for target, (power, dropped) in rows.items():
            staged = outputs.staged_path(target) if extend else directory / target.name
            np.savez(staged, power=power, dropped=json.dumps(dropped))
            if mode == "tfr" and extend:
                added_bytes += staged.stat().st_size - _file_size(target)

        if mode == "tfr":
            if extend:
                size = _snapshot_size(path) + added_bytes
            else:
                size = _snapshot_size(directory)
            if not new_snapshot:
                size += sum(
                    _snapshot_size(p) for p in _snapshot_paths(path.parent) if p != path
                )

        require_current()
        if mode == "tfr" and size > _TFR_MAX_BYTES:
            return _TFR_LIMIT_NOTICE
        outputs.commit()

    if new_snapshot:
        try:
            _prune_snapshots(path.parent, mode)
        except OSError:
            remove_output_path(path, directory=True)
            raise
    return ""


def load_or_compute_spectral_qc(raw_path, raw, opened_source, picks, params, mode):
    """Return power in plot order, the reused channel count, and any save notice."""
    split_paths = tuple(Path(name) for name in raw.filenames[1:])
    source = dict(
        opened_source,
        files=opened_source["files"] + [_fif_state(path) for path in split_paths],
    )

    def require_current() -> None:
        try:
            current = spectral_qc_source_state(raw_path, split_paths)
        except OSError as exc:
            raise RuntimeError(f"Could not verify the source FIF: {exc}") from exc
        if current != source:
            raise RuntimeError(
                "The source FIF changed while preparing this plot. Click Plot again."
            )

    identity = {"source": source, "parameters": params}
    serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    snapshot = (
        raw_path.parent
        / "qc"
        / "spectral"
        / mode
        / sha256(serialized.encode()).hexdigest()
    )
    axes = _read_axes(snapshot, identity, mode)
    indices = {name: index for index, name in enumerate(raw.ch_names)}
    files = [snapshot / f"ch-{indices[name]:03d}.npz" for name in picks]

    shape = None
    if axes is not None:
        shape = (axes["frequencies"].size,)
        if mode == "tfr":
            shape += (axes["times"].size,)

    power = None
    dropped = [[] for _ in picks]
    missing = []
    for index, file in enumerate(files):
        channel = _read_channel(file, shape) if shape is not None else None
        if channel is None:
            missing.append(index)
            continue
        if power is None:
            power = np.empty((len(picks), *shape), dtype=np.float64)
        power[index], dropped[index] = channel

    reused = len(picks) - len(missing)
    notice = ""
    if missing:
        channels = [picks[index] for index in missing]
        result = compute_spectral_qc(raw, channels, params, mode)
        channel_drops = {name: [] for name in channels}
        for entry in result["dropped"]:
            channel_drops[entry["channel"]].append(entry)
        rows = {
            files[index]: (values, channel_drops[name])
            for index, values, name in zip(missing, result["power"], channels)
        }
        try:
            notice = _save_snapshot(
                snapshot,
                identity,
                mode,
                result,
                rows,
                extend=axes is not None,
                require_current=require_current,
            )
        except OSError as exc:
            require_current()
            notice = f"Spectral snapshot not saved: {exc}"
        if not reused:
            return result, reused, notice
        power[missing] = result["power"]
        for index, name in zip(missing, channels):
            dropped[index] = channel_drops[name]
    else:
        require_current()

    return (
        dict(
            axes,
            power=power,
            dropped=[entry for channel in dropped for entry in channel],
        ),
        reused,
        notice,
    )
