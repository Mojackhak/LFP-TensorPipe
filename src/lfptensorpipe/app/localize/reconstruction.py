"""Reconstruction parsing helpers for Localize workflows."""

from __future__ import annotations

from concurrent.futures import TimeoutError as FutureTimeout
import json
from pathlib import Path
import re
from typing import Any

import h5py
import numpy as np
import scipy.io

from .lead_inputs import electrode_model_source
from .paths import reconstruction_mat_path


def ordinal_label(index_1based: int) -> str:
    if index_1based == 1:
        return "R"
    if index_1based == 2:
        return "L"
    suffix = "th"
    if index_1based % 10 == 1 and index_1based % 100 != 11:
        suffix = "st"
    elif index_1based % 10 == 2 and index_1based % 100 != 12:
        suffix = "nd"
    elif index_1based % 10 == 3 and index_1based % 100 != 13:
        suffix = "rd"
    return f"{index_1based}{suffix}"


def unwrap_matlab_node(value: Any) -> Any:
    current = value
    while isinstance(current, np.ndarray):
        if current.size == 0:
            return None
        current = current.flat[0]
    return current


def extract_string(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, np.str_):
        text = str(value).strip()
        return text or None
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="ignore").strip()
        return text or None
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        if value.dtype.kind in {"U", "S"}:
            text = str(value.flat[0]).strip()
            return text or None
        if value.size == 1:
            return extract_string(value.flat[0])
    return None


def extract_coords_by_space(reco: Any, space_key: str) -> list[np.ndarray]:
    space_node = unwrap_matlab_node(getattr(reco, space_key, None))
    if space_node is None or not hasattr(space_node, "coords_mm"):
        return []
    coords_cell = getattr(space_node, "coords_mm")
    if not isinstance(coords_cell, np.ndarray):
        return []
    out: list[np.ndarray] = []
    for item in coords_cell.flat:
        arr = np.asarray(item, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3:
            out.append(np.zeros((0, 3), dtype=float))
            continue
        out.append(arr)
    return out


def extract_elmodels(reco: Any, n_leads: int) -> list[str]:
    props = getattr(reco, "props", None)
    if props is None:
        return ["Unknown"] * n_leads
    values: list[str] = []
    if isinstance(props, np.ndarray):
        iterable = list(props.flat)
    else:
        iterable = [props]
    for node in iterable:
        item = unwrap_matlab_node(node)
        values.append(extract_string(getattr(item, "elmodel", None)) or "Unknown")
    if len(values) < n_leads:
        values.extend(["Unknown"] * (n_leads - len(values)))
    return values[:n_leads]


def json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        decoded = json.loads(raw)
    except Exception:
        return []
    if isinstance(decoded, list) and all(isinstance(item, str) for item in decoded):
        return decoded
    if isinstance(decoded, str):
        return [decoded]
    return []


def resolve_elspec(paths: Any, elmodel: str) -> dict[str, Any]:
    from . import service as svc

    model_key = elmodel.strip()
    model_source = electrode_model_source(paths)
    cache_key = (model_source, model_key)
    cached = svc._ELSPEC_CACHE.get(cache_key)
    if cached is not None:
        return cached

    def _task(eng: Any) -> dict[str, Any]:
        eng.workspace["lfptp_elmodel"] = model_key
        eng.eval("lfptp_opts = struct('elmodel', lfptp_elmodel);", nargout=0)
        eng.eval("lfptp_opts = ea_resolve_elspec(lfptp_opts);", nargout=0)

        matfname = str(eng.eval("char(lfptp_opts.elspec.matfname);", nargout=1)).strip()
        contact_length = float(
            eng.eval("double(lfptp_opts.elspec.contact_length);", nargout=1)
        )
        contact_spacing_raw = str(
            eng.eval(
                "jsonencode(double(lfptp_opts.elspec.contact_spacing));",
                nargout=1,
            )
        )
        try:
            contact_spacing = json.loads(contact_spacing_raw)
        except Exception:
            contact_spacing = contact_spacing_raw
        contactnames = json_list(
            str(
                eng.eval(
                    "jsonencode(cellfun(@char, lfptp_opts.elspec.contactnames, 'UniformOutput', false));",
                    nargout=1,
                )
            )
        )
        geometry = json.loads(
            str(
                eng.eval(
                    "jsonencode(rmfield(lfptp_opts.elspec, setdiff(fieldnames(lfptp_opts.elspec), "
                    "{'contact_diameter','etageidx','segment_angles','segment_angular_width','isdirected'})));",
                    nargout=1,
                )
            )
        )
        return {
            **geometry,
            "elmodel": model_key,
            "matfname": matfname,
            "contact_length": contact_length,
            "contact_spacing": contact_spacing,
            "contactnames": contactnames,
        }

    future = svc.submit_matlab_task(paths, _task)
    try:
        payload = future.result(timeout=svc._MATLAB_TASK_TIMEOUT_S)
    except FutureTimeout as exc:
        message = f"MATLAB request timed out after {int(svc._MATLAB_TASK_TIMEOUT_S)}s."
        svc._set_matlab_runtime_status("failed", message)
        raise RuntimeError(message) from exc

    names = payload.get("contactnames")
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) or not name.strip() for name in names)
    ):
        raise ValueError(
            f"Electrode model {model_key} returned incomplete contact names."
        )
    if model_source[1] is not None:
        svc._ELSPEC_CACHE[cache_key] = payload
    return payload


def template_segments(path: Path, groups) -> dict[int, tuple[float, float]]:
    """Read segment direction and outer angular span from the installed model."""
    indices = [int(i) - 1 for group in groups if np.size(group) > 1 for i in group]
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            electrode = f["electrode"]
            refs = electrode["contacts/vertices"][()].ravel()
            surfaces = {i: f[refs[i]][()].T for i in indices}
            centers = electrode["coords_mm"][()].T
    else:
        model = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)[
            "electrode"
        ]
        surfaces = {i: model.contacts[i].vertices for i in indices}
        centers = model.coords_mm
    segments = {}
    for i, vertices in surfaces.items():
        # Lead-DBS uses +Y as zero. Keep the model's own contact ordering.
        angle = np.arctan2(-centers[i, 0], centers[i, 1])
        radius = np.linalg.norm(vertices[:, :2], axis=1)
        outer = vertices[radius >= radius.max() * 0.995]
        offsets = np.angle(np.exp(1j * (np.arctan2(-outer[:, 0], outer[:, 1]) - angle)))
        segments[i] = (float(np.rad2deg(angle)), float(np.rad2deg(np.ptp(offsets))))
    return segments


def split_contactnames(
    contactnames: list[str],
) -> tuple[list[str], list[str], list[str]]:
    right: list[str] = []
    left: list[str] = []
    other: list[str] = []
    for name in contactnames:
        token = str(name).strip()
        if not token:
            continue
        match = re.search(r"\((R|L)\)\s*$", token, flags=re.IGNORECASE)
        if match is None:
            other.append(token)
            continue
        side = match.group(1).upper()
        if side == "R":
            right.append(token)
        else:
            left.append(token)
    return right, left, other


def qualified_contactnames(
    template: list[str], lead_label: str, n_contacts: int
) -> list[str]:
    out: list[str] = []
    for base in template:
        token = str(base).strip()
        if not token:
            continue
        if re.search(r"\((R|L)\)\s*$", token, flags=re.IGNORECASE):
            token = re.sub(
                r"\((R|L)\)\s*$",
                f"({lead_label})",
                token,
                flags=re.IGNORECASE,
            )
        elif f"({lead_label})" not in token:
            token = f"{token} ({lead_label})"
        out.append(token)
    if len(out) > n_contacts:
        out = out[:n_contacts]
    return out


def load_reconstruction_contacts(
    project_root: Path,
    subject: str,
    paths: Any,
) -> tuple[bool, str, dict[str, Any]]:
    """Load per-lead contact names and native/mni coordinates from reconstruction."""
    recon_path = reconstruction_mat_path(project_root, subject)
    if not recon_path.is_file():
        return False, f"Missing reconstruction file: {recon_path}", {}

    try:
        payload = scipy.io.loadmat(recon_path, squeeze_me=False, struct_as_record=False)
    except Exception as exc:  # noqa: BLE001
        return False, f"Failed to read reconstruction mat: {exc}", {}

    reco_raw = payload.get("reco")
    if not isinstance(reco_raw, np.ndarray) or reco_raw.size == 0:
        return False, "Invalid reconstruction mat: missing reco struct.", {}
    reco = unwrap_matlab_node(reco_raw)
    if reco is None:
        return False, "Invalid reconstruction mat: empty reco struct.", {}

    native_coords = extract_coords_by_space(reco, "native")
    mni_coords = extract_coords_by_space(reco, "mni")
    if not native_coords or not mni_coords:
        return False, "Reconstruction missing native/mni contact coordinates.", {}

    n_leads = min(len(native_coords), len(mni_coords))
    native_coords = native_coords[:n_leads]
    mni_coords = mni_coords[:n_leads]

    scrf_coords = extract_coords_by_space(reco, "scrf")
    angles = unwrap_matlab_node(getattr(reco, "angles", None))
    methods = np.asarray(getattr(angles, "orientationmethod", [])).ravel()
    elmodels = extract_elmodels(reco, n_leads)
    model_source = electrode_model_source(paths)
    leads: list[dict[str, Any]] = []

    for lead_idx in range(n_leads):
        lead_label = ordinal_label(lead_idx + 1)
        elmodel = elmodels[lead_idx]
        n_contacts = int(
            min(native_coords[lead_idx].shape[0], mni_coords[lead_idx].shape[0])
        )
        if n_contacts <= 0:
            contacts: list[dict[str, Any]] = []
            leads.append(
                {
                    "lead_index": int(lead_idx + 1),
                    "lead_label": lead_label,
                    "elmodel": elmodel,
                    "display_name": f"{elmodel} {lead_label}",
                    "contacts": contacts,
                }
            )
            continue

        if elmodel == "Unknown":
            return (
                False,
                f"Missing reconstruction electrode model for lead {lead_label}.",
                {},
            )
        try:
            elspec = resolve_elspec(paths, elmodel)
            all_names = elspec["contactnames"]
        except Exception as exc:
            return (
                False,
                f"Could not resolve contact names for {elmodel} {lead_label}: {exc}",
                {},
            )

        right_names, left_names, other_names = split_contactnames(all_names)
        if lead_label == "R":
            template = right_names or other_names
        elif lead_label == "L":
            template = left_names or other_names
        else:
            template = other_names
            if not template and qualified_contactnames(
                right_names, lead_label, n_contacts
            ) == qualified_contactnames(left_names, lead_label, n_contacts):
                template = right_names
        lead_names = qualified_contactnames(template, lead_label, n_contacts)
        if len(set(lead_names)) != n_contacts:
            return (
                False,
                f"Electrode model {elmodel} does not supply {n_contacts} distinct contact names for lead {lead_label}.",
                {},
            )

        contacts = []
        for ci in range(n_contacts):
            name = lead_names[ci]
            token = f"{lead_label}_{name}"
            native_xyz = native_coords[lead_idx][ci, :].astype(float)
            mni_xyz = mni_coords[lead_idx][ci, :].astype(float)
            contacts.append(
                {
                    "contact_index": int(ci),
                    "contact_name": name,
                    "token": token,
                    "native": [
                        float(native_xyz[0]),
                        float(native_xyz[1]),
                        float(native_xyz[2]),
                    ],
                    "mni": [float(mni_xyz[0]), float(mni_xyz[1]), float(mni_xyz[2])],
                }
            )

        node = unwrap_matlab_node(reco.scrf if scrf_coords else reco.native)
        markers = np.asarray(getattr(node, "markers", [])).ravel()
        marker = (
            unwrap_matlab_node(markers[lead_idx]) if lead_idx < len(markers) else None
        )
        frame = {
            k: np.asarray(getattr(marker, k, [])).ravel().tolist()
            for k in ("head", "x", "y")
        }
        leads.append(
            {
                "spec": elspec,
                "scrf": scrf_coords[lead_idx].tolist()
                if lead_idx < len(scrf_coords)
                else [],
                "markers": {
                    k: v
                    for k, v in frame.items()
                    if len(v) == 3 and np.isfinite(v).all()
                },
                "orientation_method": extract_string(methods[lead_idx])
                if lead_idx < len(methods)
                else None,
                "lead_index": int(lead_idx + 1),
                "lead_label": lead_label,
                "elmodel": elmodel,
                "display_name": f"{elmodel} {lead_label}",
                "contacts": contacts,
            }
        )

    summary = {
        "subject": subject,
        "reconstruction_path": str(recon_path),
        "n_leads": len(leads),
        "leads": leads,
    }
    if not any(lead["contacts"] for lead in leads):
        return (
            False,
            "Reconstruction has no contacts with native and MNI coordinates.",
            {},
        )
    if model_source[1] is not None:
        summary["lead_signature_elspec"] = list(model_source)
    return True, "", summary
