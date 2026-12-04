"""Face initialization for cuboid tracking."""
import cv2
import numpy as np

from rig.box_pair import BOX_M

FACE = np.array([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]], np.float64) * BOX_M / 2


class TrackingGap(ValueError):
    """No reliable measurement for this frame; retain the last accepted reference."""


def pose_from_face(points, k, d):
    polygon = np.float32(points).reshape(4, 2)
    if not cv2.isContourConvex(polygon) or cv2.contourArea(polygon) < 120:
        raise ValueError('100×100 mm 면의 네 꼭짓점을 테두리를 따라 차례로 선택하세요.')
    ok, rv, tv, errors = cv2.solvePnPGeneric(FACE, polygon, k, d, flags=cv2.SOLVEPNP_IPPE)
    if not ok or not np.isfinite(errors[0]).all() or errors[0].item() > 3:
        raise ValueError('정사각형 면과 영상 교점이 맞지 않습니다. 꼭짓점을 다시 지정하세요.')
    rotation, translation = cv2.Rodrigues(rv[0])[0], tv[0].ravel()
    if ((FACE @ rotation.T + translation)[:,2] <= 0).any():
        raise ValueError('상자 깊이를 확인할 수 없습니다.')
    return rotation, translation
