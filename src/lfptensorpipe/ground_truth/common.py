"""Shared deterministic RNG derivation and artifact export helpers for ground truth."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import savemat


def derive_seed(base_seed: int, *keys: Any) -> int:
    """Derive a deterministic 64-bit integer sub-seed from a base seed and key tuple."""
    payload = "|".join([str(int(base_seed)), *(str(key) for key in keys)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def derive_rng(base_seed: int, *keys: Any) -> np.random.Generator:
    """Create an isolated NumPy Generator keyed deterministically by ``(base_seed, *keys)``."""
    return np.random.default_rng(derive_seed(base_seed, *keys))


def build_fieldtrip_raw_struct(raw: Any) -> dict[str, Any]:
    """Convert an MNE Raw object into a FieldTrip-compatible continuous data struct."""
    data = np.asarray(raw.get_data(), dtype=np.float64)
    sfreq = float(raw.info["sfreq"])
    times = np.arange(data.shape[1], dtype=np.float64) / sfreq
    labels = np.empty((len(raw.ch_names), 1), dtype=object)
    for idx, ch_name in enumerate(raw.ch_names):
        labels[idx, 0] = str(ch_name)
    trial_cell = np.empty((1, 1), dtype=object)
    trial_cell[0, 0] = data
    time_cell = np.empty((1, 1), dtype=object)
    time_cell[0, 0] = times.reshape(1, -1)
    return {
        "label": labels,
        "fsample": np.float64(sfreq),
        "trial": trial_cell,
        "time": time_cell,
    }


def export_gt_bundle(
    out_dir: str | Path,
    stem: str,
    *,
    metadata: Mapping[str, Any],
    raw: Any | None = None,
    arrays: Mapping[str, np.ndarray] | None = None,
    extra_mat_fields: Mapping[str, Any] | None = None,
    fif_format: str | None = None,
) -> dict[str, Path]:
    """Export a standard ground-truth bundle (JSON metadata, optional NPZ, FIF, and MAT)."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    json_path = target_dir / f"{stem}.json"
    json_path.write_text(
        json.dumps(dict(metadata), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    written["json"] = json_path

    if arrays:
        npz_path = target_dir / f"{stem}.npz"
        np.savez_compressed(npz_path, **{k: np.asarray(v) for k, v in arrays.items()})
        written["npz"] = npz_path

    if raw is not None:
        fif_path = target_dir / f"{stem}.fif"
        save_options = {} if fif_format is None else {"fmt": fif_format}
        raw.save(str(fif_path), **save_options, overwrite=True, verbose="ERROR")
        written["fif"] = fif_path

        mat_path = target_dir / f"{stem}.mat"
        mat_payload: dict[str, Any] = {"data": build_fieldtrip_raw_struct(raw)}
        if extra_mat_fields:
            mat_payload.update(dict(extra_mat_fields))
        savemat(str(mat_path), mat_payload, do_compression=True)
        written["mat"] = mat_path

    return written
