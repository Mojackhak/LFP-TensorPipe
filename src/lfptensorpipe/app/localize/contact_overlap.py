"""Calculate physical contact fractions and assemble channel assignments."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.io import loadmat

from lfptensorpipe.anat.contact_geometry import (
    SOBOL_SEED,
    SPACING_MM,
    build_contact_geometry,
    build_contact_surface,
    generate_contact_samples,
)
from lfptensorpipe.anat.displacement import load_displacement_field
from lfptensorpipe.anat.mapper import points_in_mask
from lfptensorpipe.anat.repcoords import build_channel_representative_frame

from . import atlas_lookup
from .config import OVERLAP
from .reconstruction import template_segments


def _region_files(masks, name):
    return {
        p: t
        for p, t in masks["files"].items()
        if Path(p).name in (name + ".nii", name + ".nii.gz")
    }


def _physical_contacts(reconstruction, geometry, paths, subject, record, space, atlas):
    """Resolve physical dimensions and corrected frame once for each lead."""
    templates = {}
    models = {}
    scrf = next((p for p in geometry["files"] if p.endswith("_desc-scrf.mat")), None)
    correction = loadmat(scrf)["mat"] if scrf else None
    for lead in reconstruction["leads"]:
        contacts = lead["contacts"]
        if not contacts:
            continue
        coords = np.array([c["native"] for c in contacts])
        if scrf:
            stored = np.asarray(lead["scrf"])
            if stored.shape != coords.shape or not np.allclose(
                stored, nib.affines.apply_affine(correction, coords), atol=1e-5, rtol=0
            ):
                raise ValueError(
                    "Refresh the brain-shift corrected reconstruction in Lead-DBS."
                )
            coords = stored
        elif lead["scrf"]:
            raise ValueError(
                "The SCRF reconstruction has no matching brain-shift transform. Refresh it in Lead-DBS."
            )
        model = lead["elmodel"]
        if model not in models:
            spec = dict(lead["spec"])
            if not spec.get("contact_diameter") or not spec.get("etageidx"):
                raise ValueError(f"Missing contact dimensions or levels for {model}.")
            if spec.get("isdirected") and "segment_angular_width" not in spec:
                path = (
                    paths.leaddbs_dir
                    / "templates/electrode_models"
                    / (spec["matfname"] + ".mat")
                )
                templates[str(path)] = path.stat().st_mtime_ns
                spec["segments"] = template_segments(path, spec["etageidx"])
            models[model] = spec
        shapes = build_contact_geometry(coords, models[model], lead["markers"])
        method = lead["orientation_method"] or ""
        for i, c in enumerate(contacts):
            token = c["token"]
            g = shapes[i]
            segmented = g.width < 360
            status = "not_applicable"
            if segmented:
                status = (
                    "unconfirmed"
                    if method.strip().lower() in ("", "none", "unknown", "unconfirmed")
                    else "recorded"
                )
            shape = dict(
                diameter_mm=g.diameter, length_mm=g.length, angular_width_deg=g.width
            )
            for name, vector in zip(
                ("center", "radial", "axis"), (g.center, g.basis[0], g.basis[2])
            ):
                shape.update({f"{name}_{a}": float(v) for a, v in zip("xyz", vector)})
            row = dict(
                subject=subject,
                record=record,
                space=space,
                atlas=atlas,
                lead=lead["lead_label"],
                contact=token,
                elmodel=model,
                geometry="sector" if segmented else "cylinder",
                geometry_space="scrf" if scrf else "native",
                **shape,
                orientation_method=method if segmented else "",
                orientation_status=status,
                contact_volume_mm3=g.volume,
                sample_count=2**g.power,
            )
            for a, pos, mni in zip("xyz", coords[i], c["mni"]):
                row[f"position_{a}"] = pos
                row[f"mni_{a}"] = mni
            yield row, shape, g
    geometry["templates"] = templates


def _load_masks(masks, name):
    loaded = []
    for file in _region_files(masks, name):
        image = nib.load(file)
        loaded.append(
            (image.get_fdata() > masks["threshold"], np.linalg.inv(image.affine))
        )
    if not loaded:
        raise ValueError(f"No atlas mask found for {name}.")
    return loaded


def _compute_contacts(
    reconstruction,
    geometry,
    masks,
    regions,
    previous,
    old_masks,
    map_points,
    paths,
    subject,
    record,
    space,
):
    old_rows = {}
    old_surfaces = {}
    unchanged = set()
    if previous is not None:
        old_rows = previous.set_index("contact").to_dict("index")
        old_surfaces = previous.attrs["surfaces"]
        if (
            masks["threshold"] == old_masks["threshold"]
            and masks["atlas"] == old_masks["atlas"]
        ):
            unchanged = {
                r
                for r in regions
                if _region_files(masks, r) == _region_files(old_masks, r)
            }

    loaded_masks = {}
    samples = {}
    surfaces = {}
    rows = []
    for row, shape, g in _physical_contacts(
        reconstruction, geometry, paths, subject, record, space, masks["atlas"]
    ):
        token = row["contact"]
        old = old_rows.get(token, {})
        same = all(old.get(k) == v for k, v in shape.items())
        if same:
            surfaces[token] = old_surfaces[token]
        if not same or len(unchanged) != len(regions):
            key = (g.diameter, g.length, g.width)
            if key not in samples:
                samples[key] = generate_contact_samples(g)
            points = samples[key] @ g.basis + g.center
            if same:
                mapped = map_points(points)
            else:
                vertices, faces = build_contact_surface(g)
                result = map_points(np.vstack((points, vertices)))
                mapped = result[: len(points)]
                surfaces[token] = (result[len(points) :].copy(), faces)
        for name in regions:
            fraction = name + "_overlap"
            if same and name in unchanged:
                row[fraction] = old[fraction]
            else:
                if name not in loaded_masks:
                    loaded_masks[name] = _load_masks(masks, name)
                hit = np.zeros(len(mapped), dtype=bool)
                for mask, inv in loaded_masks[name]:
                    hit |= points_in_mask(mapped, mask, inv)
                row[fraction] = float(hit.mean())
            row[fraction + "_mm3"] = row[fraction] * g.volume
            row[name + "_in"] = row[fraction] > 0
        rows.append(row)
    table = pd.DataFrame(rows)
    table.attrs["surfaces"] = surfaces
    return table


def assign_channel_region_overlap(frame, contacts, regions):
    """Keep independent labels for all selected regions and both channel endpoints."""
    by_token = contacts.set_index("contact")
    rows = []
    for entry in frame.itertuples():
        tokens = [entry.anode]
        if entry.cathode.lower() not in ("case", "ground"):
            tokens.append(entry.cathode)
        ends = by_token.loc[tokens]
        status = set(ends.orientation_status)
        orientation = (
            "unconfirmed"
            if "unconfirmed" in status
            else "recorded"
            if "recorded" in status
            else "not_applicable"
        )
        row = dict(region_assignment=OVERLAP, orientation_status=orientation)
        for region in regions:
            row[region + "_overlap"] = ends[region + "_overlap"].mean()
            row[region + "_in"] = bool(ends[region + "_in"].any())
        rows.append(row)
    return pd.concat([frame, pd.DataFrame(rows, index=frame.index)], axis=1)


def compute_contact_region_overlap(
    *,
    project_root,
    subject,
    record,
    paths,
    params,
    saved,
    mappings,
    previous,
    load_contacts,
    old_frame,
):
    geometry = params["geometry_inputs"]
    masks = params["region_inputs"]
    regions = params["selected_regions_signature"]
    space = params["space"]
    previous_geometry = saved.get("geometry_inputs", {})
    transform = {
        p: t
        for p, t in geometry["files"].items()
        if not p.endswith("_desc-reconstruction.mat")
    }
    params["sampling"] = {"spacing_mm": SPACING_MM, "sobol_seed": SOBOL_SEED}
    warp = next((p for p in transform if p.endswith("_desc-ants.nii.gz")), None)
    params["point_transform"] = "ants_displacement" if warp else "lead_dbs"
    mapper = None

    def map_points(points):
        nonlocal mapper
        if warp:
            if mapper is None:
                mapper = load_displacement_field(Path(warp))
            return mapper(points)
        anchors = (
            [] if "fsl" in geometry["method"] or "fnirt" in geometry["method"] else None
        )
        result = atlas_lookup.default_map_native_to_mni(
            project_root, subject, points, paths, corrected=True, anchor_files=anchors
        )
        if anchors:
            prior_anchor = geometry["anchor_file"]
            if prior_anchor and prior_anchor != anchors[0]:
                geometry["files"].pop(prior_anchor, None)
            geometry["anchor_file"] = anchors[0]
            geometry["files"][anchors[0]] = Path(anchors[0]).stat().st_mtime_ns
        if not np.isfinite(result).all() or result.shape != points.shape:
            raise ValueError("Invalid mapped contact coordinates.")
        return result

    if previous is not None:
        old_transform = {
            p: t
            for p, t in previous_geometry["files"].items()
            if not p.endswith("_desc-reconstruction.mat")
        }
        if (
            transform != old_transform
            or geometry["method"] != previous_geometry["method"]
            or geometry["preop_images"] != previous_geometry["preop_images"]
            or saved.get("sampling") != params["sampling"]
            or saved.get("space") != space
        ):
            previous = None
    if (
        previous is not None
        and previous_geometry == geometry
        and saved["region_inputs"] == masks
        and saved.get("lead_signature_elspec") == params.get("lead_signature_elspec")
    ):
        contacts = previous
    else:
        contacts = _compute_contacts(
            load_contacts(),
            geometry,
            masks,
            regions,
            previous,
            saved.get("region_inputs", {}),
            map_points,
            paths,
            subject,
            record,
            space,
        )
    params["geometry_space"] = contacts.iloc[0].geometry_space
    params["contact_models"] = (
        contacts[
            [
                "lead",
                "elmodel",
                "diameter_mm",
                "length_mm",
                "angular_width_deg",
                "orientation_method",
                "orientation_status",
                "sample_count",
            ]
        ]
        .drop_duplicates()
        .to_dict("records")
    )
    params["unconfirmed_orientation"] = bool(
        contacts.orientation_status.eq("unconfirmed").any()
    )
    # The stored physical positions include any active brain-shift correction.
    # A midpoint commutes with that affine correction.
    summary = {
        "leads": [
            {
                "contacts": [
                    dict(
                        token=row.contact,
                        native=[row.position_x, row.position_y, row.position_z],
                        mni=[row.mni_x, row.mni_y, row.mni_z],
                    )
                    for row in contacts.itertuples()
                ]
            }
        ]
    }

    def map_midpoints(points):
        if old_frame is None or previous is None:
            return map_points(points)
        positions = previous.set_index("contact")[
            ["position_x", "position_y", "position_z"]
        ]
        known = {}
        for row in old_frame.itertuples():
            if row.rep_coord == "Mid":
                midpoint = (
                    positions.loc[row.anode].values + positions.loc[row.cathode].values
                ) / 2
                known[tuple(midpoint)] = [row.mni_x, row.mni_y, row.mni_z]
        missing = [p for p in points if tuple(p) not in known]
        if missing:
            for p, mni in zip(missing, map_points(np.asarray(missing))):
                known[tuple(p)] = mni
        return np.array([known[tuple(p)] for p in points])

    frame = build_channel_representative_frame(
        subject=subject,
        record=record,
        space=space,
        atlas=params["atlas"],
        reconstruction=summary,
        mappings=mappings,
        map_native_to_mni_fn=map_midpoints,
    )
    return assign_channel_region_overlap(frame, contacts, regions), contacts
