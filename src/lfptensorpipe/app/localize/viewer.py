"""Contact viewer launch helpers for Localize."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from lfptensorpipe.app.runlog_store import read_run_log
from lfptensorpipe.io.pkl_io import load_pkl

from .config import OVERLAP
from .paths import (
    CONTACT_STEM,
    LEAD_DBS,
    localize_representative_csv_path,
    source_results,
)


def can_open_contact_viewer(paths: Any) -> tuple[bool, str]:
    if not paths.leaddbs_dir.exists():
        return False, f"Invalid Lead-DBS path: {paths.leaddbs_dir}"
    if not paths.matlab_root.exists():
        return False, f"Invalid MATLAB installation path: {paths.matlab_root}"
    return True, "Contact viewer preconditions are satisfied."


def display_contacts(eng, csv_path: Path, atlas: str) -> None:
    """Pass only the applied result's small display mesh across the Engine bridge."""
    receipt = source_results(
        read_run_log(csv_path.parent / "lfptensorpipe_log.json")
    ).get(LEAD_DBS, {})
    identity = str(receipt.get("result_generation_id", ""))
    vertices, faces = [], []
    if receipt.get("region_assignment") == OVERLAP:
        import matlab

        path = csv_path.with_name(CONTACT_STEM + ".pkl")
        surfaces = load_pkl(path).attrs["surfaces"]
        offset = 1
        for v, f in surfaces.values():
            vertices.append(v)
            faces.append(f + offset)
            offset += len(v)
        vertices = matlab.double(np.concatenate(vertices).tolist())
        faces = matlab.double(np.concatenate(faces).tolist())
        identity += str(path.stat().st_mtime_ns)
    eng.feval(
        "contact_viewer", str(csv_path), atlas, vertices, faces, identity, nargout=0
    )


def default_contact_viewer_launcher(csv_path: Path, atlas: str, paths: Any) -> None:
    from .service import submit_matlab_task

    submit_matlab_task(
        paths, lambda eng: display_contacts(eng, csv_path, atlas)
    ).result()


def launch_contact_viewer(
    *,
    project_root: Path,
    subject: str,
    record: str,
    atlas: str,
    paths: Any,
    launcher: Callable[[Path, str, Any], None] | None,
    can_open_contact_viewer_fn: Callable[
        [Any], tuple[bool, str]
    ] = can_open_contact_viewer,
    default_launcher_fn: Callable[
        [Path, str, Any], None
    ] = default_contact_viewer_launcher,
) -> tuple[bool, str]:
    ok, message = can_open_contact_viewer_fn(paths)
    if not ok:
        return False, message

    csv_path = localize_representative_csv_path(project_root, subject, record)
    if not csv_path.is_file():
        return False, f"Missing Localize representative CSV: {csv_path}"

    try:
        run_launcher = launcher or default_launcher_fn
        run_launcher(csv_path, atlas, paths)
    except Exception as exc:
        return False, f"Contact Viewer launch failed: {exc}"
    return True, "Contact Viewer opened."
