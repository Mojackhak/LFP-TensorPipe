"""Sample a Lead-DBS ANTs displacement field on its native reference grid."""

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates


def load_displacement_field(path: Path):
    """Return a mapper owning the field for the duration of one Apply."""
    image = nib.load(path)
    if len(image.shape) != 5 or image.shape[3:] != (1, 3):
        raise ValueError(f"Expected a 3D ANTs displacement field in {path}.")
    inv = np.linalg.inv(image.affine)
    field = np.asarray(image.dataobj)[:, :, :, 0, :]
    # ITK stores displacement-vector intent in RAS, and generic vectors in LPS.
    sign = np.array(
        [1, 1, 1] if int(image.header["intent_code"]) == 1006 else [-1, -1, 1]
    )

    def map_points_to_template(points: np.ndarray) -> np.ndarray:
        vox = nib.affines.apply_affine(inv, points).T
        mapped = points.copy()
        for i in range(3):
            mapped[:, i] += sign[i] * map_coordinates(
                field[..., i], vox, order=1, mode="constant", cval=np.nan
            )
        if not np.isfinite(mapped).all():
            raise ValueError(
                f"Contact points outside the valid displacement field in {path}."
            )
        return mapped

    return map_points_to_template
