"""Physical contact envelopes in the reconstruction's millimetre coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log2, pi

import numpy as np
from scipy.stats import qmc

SPACING_MM = 0.025
SOBOL_SEED = 42


@dataclass(frozen=True)
class ContactGeometry:
    center: np.ndarray
    basis: np.ndarray  # Radial centreline, transverse and axial unit vectors.
    diameter: float
    length: float
    width: float

    @property
    def volume(self):
        return pi * (self.diameter / 2) ** 2 * self.length * self.width / 360

    @property
    def power(self):
        return ceil(log2(self.volume / SPACING_MM**3))


def _unit(vector):
    size = np.linalg.norm(vector)
    if not np.isfinite(size) or size == 0:
        raise ValueError("Cannot resolve contact axis or segment orientation.")
    return vector / size


def build_contact_geometry(coords, spec, markers):
    """Construct one envelope per physical contact, indexed in model order."""
    diameter, length = float(spec["contact_diameter"]), float(spec["contact_length"])
    groups = [np.atleast_1d(group).astype(int) - 1 for group in spec["etageidx"]]
    if (
        not np.isfinite([diameter, length]).all()
        or min(diameter, length) <= 0
        or not np.isfinite(coords).all()
        or len(groups) < 2
        or sorted(np.concatenate(groups)) != list(range(len(coords)))
    ):
        raise ValueError("Incomplete physical contact dimensions or layer coordinates.")
    centers = np.array([coords[idx].mean(axis=0) for idx in groups])
    geometry = {}
    for level, ids in enumerate(groups):
        center = centers[level]
        z = _unit(centers[min(level + 1, len(groups) - 1)] - centers[max(level - 1, 0)])
        if len(ids) == 1:
            # A ring has no orientation dependency.
            reference = [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0]
            x = _unit(np.cross(z, reference))
            basis = np.array([x, np.cross(z, x), z])
            geometry[int(ids[0])] = ContactGeometry(
                center, basis, diameter, length, 360.0
            )
            continue

        # The segment coordinates are on the outer wall. Use the layer axis
        # for the sector origin and the reconstructed transverse frame for roll.
        y = None
        if "head" in markers:
            for key in ("y", "x"):
                if key not in markers:
                    continue
                vector = np.subtract(markers[key], markers["head"])
                vector = vector - (vector @ z) * z
                if np.linalg.norm(vector) > 0:
                    y = _unit(vector if key == "y" else np.cross(z, vector))
                    x = np.cross(y, z)
                    break
        for j, index in enumerate(ids):
            if "segment_angular_width" in spec:
                width = float(spec["segment_angular_width"])
                angle = spec["segment_angles"][j]
            else:
                angle, width = spec["segments"][int(index)]
            if not 0 < width < 360:
                raise ValueError("Unknown segment angular width.")
            if y is not None:
                a = np.deg2rad(angle)
                radial = np.cos(a) * y - np.sin(a) * x
            else:
                radial = coords[index] - center
                radial = _unit(radial - (radial @ z) * z)
            basis = np.array([radial, np.cross(z, radial), z])
            geometry[int(index)] = ContactGeometry(
                center, basis, diameter, length, width
            )
    return geometry


def generate_contact_samples(g: ContactGeometry) -> np.ndarray:
    """Equal-volume local samples in squared radius, azimuth and height."""
    u = qmc.Sobol(d=3, scramble=True, seed=SOBOL_SEED).random_base2(g.power)
    radius = np.sqrt(u[:, 0]) * g.diameter / 2
    theta = (u[:, 1] - (0.5 if g.width < 360 else 0)) * np.deg2rad(g.width)
    return np.column_stack(
        (radius * np.cos(theta), radius * np.sin(theta), (u[:, 2] - 0.5) * g.length)
    )


def build_contact_surface(g: ContactGeometry):
    """Return a closed display mesh with zero-based triangle indices."""
    n = ceil(g.width / 7.5)
    theta = np.linspace(-0.5, 0.5, n + 1) * np.deg2rad(g.width)
    arc = np.column_stack((np.cos(theta), np.sin(theta))) * (g.diameter / 2)
    xy = np.vstack(([0.0, 0.0], arc))
    m = len(xy)
    vertices = np.column_stack(
        (np.tile(xy, (2, 1)), np.repeat([-0.5, 0.5], m) * g.length)
    )
    faces = []
    for i in range(1, n + 1):
        faces.extend(
            [
                (0, i + 1, i),
                (m, m + i, m + i + 1),
                (i, i + 1, i + m),
                (i + 1, i + m + 1, i + m),
            ]
        )
    if g.width < 360:
        faces.extend([(0, 1, m), (1, m + 1, m), (m - 1, 0, m), (m - 1, m, 2 * m - 1)])
    return vertices @ g.basis + g.center, np.array(faces)
