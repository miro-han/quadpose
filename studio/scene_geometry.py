"""Camera glyphs in the metric CAM 01 frame used by the Studio tracker."""
import numpy as np

from rig.live_cuboid import calibrated_views


def camera_layout(rig):
    if not rig:
        return []
    cameras = []
    try:
        for view in calibrated_views(rig):
            width, height = view.image_size
            if (width <= 1 or height <= 1 or view.rotation.shape != (3, 3) or
                    view.intrinsic.shape != (3, 3) or min(view.intrinsic[0, 0], view.intrinsic[1, 1]) <= 0):
                return []
            # Four pinhole image rays at a display depth of 100 mm. Row rays
            # transform camera -> CAM 01 by right multiplication with R.
            pixels = [[0, 0, 1], [width-1, 0, 1], [width-1, height-1, 1], [0, height-1, 1]]
            rays = np.linalg.solve(view.intrinsic, np.transpose(pixels)).T
            center_mm = 1000 * view.center
            plane = center_mm + 100 * (rays @ view.rotation)
            if (not np.isfinite(plane).all() or not np.allclose(view.rotation.T @ view.rotation, np.eye(3), atol=1e-5)
                    or np.linalg.det(view.rotation) < 0):
                return []
            cameras.append(dict(slot=int(view.name), center_mm=center_mm.tolist(),
                                forward=view.rotation[2].tolist(), image_plane_mm=plane.tolist()))
    except (KeyError, IndexError, TypeError, ValueError, np.linalg.LinAlgError):
        # An old or incomplete calibration must not prevent playback of the measurements.
        return []
    return cameras
