"""Input crop geometry for CAD keypoint inference."""
import cv2


ROI_SIZE = 192
HEATMAP_SIZE = 48


def extract_roi_sample(img, bbox, *, roi_size=ROI_SIZE, pad_scale=1.35):
    """Crop a square image and return its pixel-to-camera transform."""
    x0, y0, x1, y1 = bbox
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(x1 - x0, y1 - y0, 32) * pad_scale
    half = 0.5 * side
    rx0, ry0 = int(round(cx - half)), int(round(cy - half))
    rx1, ry1 = int(round(cx + half)), int(round(cy + half))
    rw, rh = max(1, rx1 - rx0), max(1, ry1 - ry0)

    h, w = img.shape[:2]
    # Pad with border replication if ROI extends outside frame
    pad_l = max(0, -rx0)
    pad_t = max(0, -ry0)
    pad_r = max(0, rx1 - w)
    pad_b = max(0, ry1 - h)
    src = img[max(0, ry0):min(h, ry1), max(0, rx0):min(w, rx1)]
    if pad_l or pad_t or pad_r or pad_b:
        src = cv2.copyMakeBorder(src, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    crop = cv2.resize(src, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR)
    sx, sy = roi_size / float(rw), roi_size / float(rh)
    return crop, (rx0, ry0, sx, sy)
