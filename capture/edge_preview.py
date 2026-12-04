"""Live preview filters. Capture and recording keep the original camera frames."""
import sys

import cv2
import numpy as np

from perception.edges.check_segments import extract
from perception.segmentation.sam_session import CHECKPOINT, CONFIG, SOURCE

RAW = "원본"
CANNY = "Canny"
LINES = "Canny + LSD"
OBJECT = "SAM 2 · 물체 엣지"


class EdgePreview:
    """Use from one processing thread, sharing the detector and SAM weights."""
    def __init__(self):
        self.detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV)
        self.predictor = None

    def segment(self, frame, box):
        import torch
        if self.predictor is None:
            if not CHECKPOINT.is_file() or not (SOURCE / 'sam2').is_dir():
                raise RuntimeError('SAM 2 모델이 없습니다. Setup_Project.cmd를 실행하세요.')
            if str(SOURCE) not in sys.path:
                sys.path.insert(0, str(SOURCE))
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = build_sam2(CONFIG, str(CHECKPOINT), device=device, apply_postprocessing=False)
            self.predictor = SAM2ImagePredictor(model)
        with torch.inference_mode():
            self.predictor.set_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            masks, _, _ = self.predictor.predict(box=np.asarray(box, np.float32), multimask_output=False)
        return masks[0].astype(np.uint8)

    def render(self, frame, mode, region=None):
        height, width = frame.shape[:2]
        scale = min(1., 640 / max(width, height))
        preview = cv2.resize(frame, (max(1, round(width*scale)), max(1, round(height*scale))),
                             interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
        if mode == CANNY:
            edge = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.2), 15, 45, L2gradient=True)
            return cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR), ""
        h, w = gray.shape
        mask = None
        if mode == OBJECT:
            if region is None:
                return preview, "물체를 드래그해 선택"
            box = np.asarray(region) * [w-1, h-1, w-1, h-1]
            mask = self.segment(preview, box)
            if not mask.any():
                return preview, "마스크 없음 · 물체를 다시 선택"
            mask = cv2.dilate(mask, np.ones((5, 5), np.uint8)).astype(bool)
        edges, candidates = extract(gray, self.detector, (0, 0, w-1, h-1), 12, .35)
        selected = edges > 0
        if mask is not None:
            selected &= mask
        preview[selected] = (255, 220, 35)
        strokes = np.zeros_like(edges)
        count = 0
        for line in candidates:
            if not line["candidate"]:
                continue
            a, b = np.rint(line["endpoints_px"]).astype(int).reshape(2, 2)
            if mask is not None:
                xy = np.linspace(a, b, 21).round().astype(int)
                if mask[xy[:, 1].clip(0, h-1), xy[:, 0].clip(0, w-1)].mean() < .6:
                    continue
            cv2.line(strokes, a, b, 255, 2)
            count += 1
        lines = strokes > 0
        if mask is not None:
            lines &= mask
        preview[lines] = (10, 150, 255)
        return preview, f"선분 {count}개"
