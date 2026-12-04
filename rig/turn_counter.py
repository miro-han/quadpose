"""Unwrap rotation about a continuous spin axis from verified camera poses."""
import cv2
import numpy as np

MAX_STEP_NS = 650_000_000
MAX_STEP_DEG = 40


class TurnCounter:
    def __init__(self):
        self.completed = 0
        self.last_segment = None
        self.degrees = 0.
        self.interrupt()

    def interrupt(self):
        if abs(self.degrees)>=15:
            self.last_segment = self.degrees
        self.start = self.previous = self.axis = self.radial = self.stamp = None
        self.degrees = self.wrapped = self.cycle_origin = 0.

    def update(self, rotation, stamp):
        if self.stamp is not None and not 0 < stamp-self.stamp <= MAX_STEP_NS:
            self.interrupt()
        if self.start is None:
            self.start = self.previous = rotation.copy()
            self.stamp = stamp
            return
        increment = cv2.Rodrigues(rotation @ self.previous.T)[0].ravel()
        if np.linalg.norm(increment)>np.deg2rad(MAX_STEP_DEG):
            self.interrupt()
            self.update(rotation,stamp)
            return
        self.previous, self.stamp = rotation.copy(), stamp
        relative = rotation @ self.start.T
        if self.axis is None:
            rv = cv2.Rodrigues(relative)[0].ravel()
            angle = np.linalg.norm(rv)
            if angle<np.deg2rad(15):
                self.degrees = np.rad2deg(angle)
                return
            self.degrees = 0.
            self.axis = rv/angle
            basis = np.eye(3)[np.argmin(np.abs(self.axis))]
            self.radial = np.cross(self.axis,basis)
            self.radial /= np.linalg.norm(self.radial)
        if self.axis @ relative @ self.axis < np.cos(np.deg2rad(35)):
            self.interrupt()
            self.update(rotation,stamp)
            return
        radial = relative @ self.radial
        wrapped = np.rad2deg(np.arctan2(np.cross(self.radial,radial)@self.axis,self.radial@radial))
        self.degrees += (wrapped-self.wrapped+180)%360-180
        self.wrapped = wrapped
        travel = self.degrees-self.cycle_origin
        # Allow a small endpoint tolerance for noisy stereo poses, only when
        # the full 3D orientation has also returned to the starting attitude.
        near_start = np.trace(relative)>1+2*np.cos(np.deg2rad(8))
        if abs(travel)>=360 or (abs(travel)>=355 and near_start):
            self.completed += 1
            self.cycle_origin += np.sign(travel)*360

    def summary(self, waiting=False):
        text = '회전 측정 대기' if waiting else f'이번 연속 회전 {self.degrees:+.0f}°'
        if self.last_segment is not None:
            text += f'   ·   끊기기 전 {self.last_segment:+.0f}°'
        return text+f'   ·   확인된 회전 {self.completed}바퀴'
