"""Image-based front-face proposals for the known square-faced cuboid."""
import cv2
import numpy as np


def front_faces(frame, limit=8):
    height, width = frame.shape[:2]
    scale = min(1., 800 / width)
    gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    # A dark face can have a broken Canny outline where it meets its shadow.
    # Add closed regions as proposals. The tracker still checks every camera.
    otsu, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark_cutoff = (np.percentile(blurred, 2) + otsu) / 2
    _, dark = cv2.threshold(blurred, dark_cutoff, 255, cv2.THRESH_BINARY_INV)
    regions, _ = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in (*contours, *regions):
        area = cv2.contourArea(contour)
        if not max(100, gray.size * .0006) < area < gray.size * .60:
            continue
        perimeter = cv2.arcLength(contour, True)
        quad = cv2.approxPolyDP(contour, .024 * perimeter, True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        points = quad.reshape(4, 2).astype(np.float32) / scale
        if (points.min(axis=0) < 2).any() or (points.max(axis=0) >= [width-2, height-2]).any():
            continue
        if cv2.contourArea(points, oriented=True) < 0:
            points = points[::-1]
        points = np.roll(points, -points.sum(axis=1).argmin(), axis=0)
        sides = np.linalg.norm(np.roll(points, 1, axis=0) - points, axis=1)
        ratio = sides.min() / max(1, sides.max())
        if ratio < .38:
            continue
        center_distance = np.linalg.norm(points.mean(axis=0) / [width, height] - .5)
        score = ratio * np.sqrt(area / gray.size) / (1 + center_distance * 2)
        candidates.append((score, points))
    selected = []
    for _, points in sorted(candidates, key=lambda item: -item[0]):
        if any(np.linalg.norm(points - old, axis=1).mean() < 8 / scale for old in selected):
            continue
        selected.append(points)
        if len(selected) == limit:
            break
    return selected
