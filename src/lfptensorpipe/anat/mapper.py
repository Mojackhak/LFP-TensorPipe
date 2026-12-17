"""Map MNI-space DBS contact coordinates to atlas region masks."""

from __future__ import annotations

import nibabel as nib
import numpy as np


def points_in_region(
    coords: np.ndarray, region_nii_path: str, threshold: float
) -> np.ndarray:
    """Return whether each MNI coordinate falls inside one atlas mask."""
    img = nib.load(region_nii_path)
    return points_in_mask(
        coords, img.get_fdata() > threshold, np.linalg.inv(img.affine)
    )


def points_in_mask(
    coords: np.ndarray, data: np.ndarray, inv_affine: np.ndarray
) -> np.ndarray:
    """Query a loaded binary region using the same nearest-voxel convention."""

    coords_arr = np.asarray(coords, dtype=float)
    vox = nib.affines.apply_affine(inv_affine, coords_arr)
    ijk = np.round(vox).astype(int)

    x_max, y_max, z_max = data.shape
    valid = (
        (ijk[:, 0] >= 0)
        & (ijk[:, 0] < x_max)
        & (ijk[:, 1] >= 0)
        & (ijk[:, 1] < y_max)
        & (ijk[:, 2] >= 0)
        & (ijk[:, 2] < z_max)
    )

    inside = np.zeros(coords_arr.shape[0], dtype=bool)
    if np.any(valid):
        vi, vj, vk = ijk[valid].T
        inside[valid] = data[vi, vj, vk]
    return inside
