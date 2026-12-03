"""Local three-view tracking of the scanned stepped specimen in its measured body frame."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from rig.vision_motion import SilhouetteMotion


MODEL_ID = 'stepped-specimen-v1'
ASSET = Path(__file__).resolve().parents[1]/'models'/'stepped_specimen.npz'


@lru_cache(maxsize=1)
def specimen():
    with np.load(ASSET, allow_pickle=False) as data:
        return dict(id=MODEL_ID, label='계단형 시편', vertices_mm=data['vertices_mm'].astype(float).round(2).tolist(),
                    faces=data['faces'].tolist(), calibration_id=str(data['calibration_id']),
                    reference_center_mm=(data['origin']*1000).tolist())


class SpecimenMotion(SilhouetteMotion):
    """Reproduce the manually annotated historical experiment."""
    def __init__(self, rig):
        super().__init__(rig,specimen())

    def foreground(self, crop, slot):
        gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        threshold,_ = cv2.threshold(gray,0,255,cv2.THRESH_OTSU)
        # This specimen is dark and nearly neutral. Remove the warm-coloured hand
        # before finding components, so its silhouette does not grow as it is lifted.
        b, _, r = cv2.split(crop)
        return np.uint8((gray < np.clip(threshold,45,70)) & (r.astype(int)-b.astype(int) < 24))*255
