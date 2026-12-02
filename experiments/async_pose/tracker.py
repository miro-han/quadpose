"""One calibrated camera supplies one metric pose at its own reception time."""
import cv2
import numpy as np

from pose.fusion import Pose
from rig.frame_detector import FrameDetector, SCALE, protrudes_into_background
from rig.frame_motion import CornerTracks
from rig.silhouette_pose import fit_edges, observed_edges
from rig.surface_pose import point_residuals, supported

from .fusion import Estimate, angle


def small_gray(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


def gradients(gray):
    return (cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1),
            cv2.Canny(gray, 25, 65))


class CameraTracker:
    def __init__(self, rig, slot, features):
        self.index = slot - 1
        self.detector = FrameDetector(rig, (self.index,))
        self.camera = self.detector.cameras[0]
        self.features = features  # Stateless extraction in the replay's serial event loop.
        self.track = None
        self.templates = []
        self.last_search = None
        self.last_stamp = -1
        self.search = cv2.SIFT_create(nfeatures=650, contrastThreshold=.012, edgeThreshold=8, sigma=1.2)

    def remember(self, pose, gray):
        if any(angle(pose.rotation, r) < 25 for r, _ in self.templates):
            return
        images = [None] * len(self.features.detector.cameras)
        images[self.index] = gray
        template = self.features.surface_features(pose, images)[self.index]
        if template is not None and len(template.local) >= 6:
            if len(self.templates) == 5:
                self.templates.pop(1)
            self.templates.append((pose.rotation.copy(), template))

    def initialize(self, pose, frame, stamp, *, verify=False):
        gray = small_gray(frame)
        if verify:
            edges = observed_edges(self.detector, pose, 0, gradients(gray), SCALE)
            if not edges[-1] or protrudes_into_background(gray, self.detector.geometry.pixels(pose, 0)):
                return False
        self.track = self.features.image_tracks(pose, self.index, gray, stamp)
        self.last_stamp = stamp
        self.remember(pose, gray)
        return self.track is not None or bool(self.templates)

    def fit(self, track, grad, method):
        if track is None or len(track.points) < 6:
            return None
        cam = self.camera
        distortion = self.detector.geometry.dist[0]
        pixels = (track.points + .5) / SCALE - .5
        ok, rv, tv, inliers = cv2.solvePnPRansac(
            track.local, pixels, cam.intrinsic, distortion, iterationsCount=60,
            reprojectionError=4/SCALE, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers) < 6:
            return None
        ids = inliers.ravel()
        rv, tv = cv2.solvePnPRefineLM(track.local[ids], pixels[ids], cam.intrinsic, distortion, rv, tv)
        pose = Pose(cam.rotation.T @ cv2.Rodrigues(rv)[0], cam.center + cam.rotation.T @ tv.ravel())
        if point_residuals(self.detector, pose, 0, track) is None:
            return None
        fit = fit_edges(self.detector, pose, [grad], SCALE)
        if fit is None:
            return None
        pose = fit[0]
        terms = point_residuals(self.detector, pose, 0, track)
        good = None if terms is None else supported(track, terms[0], 5)
        if good is None or protrudes_into_background(track.image, self.detector.geometry.pixels(pose, 0)):
            return None
        error = np.median(np.linalg.norm(terms[0][good], axis=1))
        return Estimate(track.stamp, pose, float(good.mean() / (1 + error)), method)

    def recover(self, gray, stamp, grad):
        if not self.templates or (self.last_search is not None and stamp-self.last_search < 200_000_000):
            return None
        self.last_search = stamp
        # Search the current image. Loss of flow invalidates its old pixel locations.
        mask = np.uint8(gray < 95)*255
        points, desc = self.search.detectAndCompute(gray, mask)
        if desc is None or len(points) < 6:
            return None
        for _, template in reversed(self.templates):
            matcher = self.features.matcher
            forward = matcher.knnMatch(template.descriptors, desc, k=2)
            reverse = matcher.match(desc, template.descriptors)
            matches = [a for a,b in forward if a.distance < .72*b.distance
                       and reverse[a.trainIdx].trainIdx == a.queryIdx]
            if len(matches) < 6:
                continue
            local = template.local[[m.queryIdx for m in matches]]
            xy = np.float32([points[m.trainIdx].pt for m in matches])
            track = CornerTracks(local, xy, np.ones(len(xy), bool), gray, stamp, stamp)
            estimate = self.fit(track, grad, 'appearance')
            if estimate is not None:
                return estimate
        return None

    def update(self, frame, stamp):
        if stamp <= self.last_stamp:
            raise ValueError('camera timestamps must increase')
        self.last_stamp = stamp
        gray = small_gray(frame)
        grad = gradients(gray)
        if self.track is not None:
            self.track = self.track.advance(gray, stamp)
        estimate = self.fit(self.track, grad, 'flow')
        if estimate is None:
            estimate = self.recover(gray, stamp, grad)
        if estimate is not None:
            self.track = self.features.image_tracks(estimate.pose, self.index, gray, stamp)
            self.remember(estimate.pose, gray)
        return estimate
