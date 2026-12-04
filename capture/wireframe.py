"""Draw accepted stereo poses in a fixed oblique view of camera 1 coordinates."""
from collections import deque

import numpy as np

from pose.fusion import EDGES, visible


class Wireframe:
    def __init__(self):
        self.trail = deque(maxlen=500)

    def gap(self):
        if self.trail and self.trail[-1] is not None:
            self.trail.append(None)

    def draw(self, canvas, tracker, overlays=None):
        canvas.delete('all')
        width, height = canvas.winfo_width(), canvas.winfo_height()
        canvas.create_rectangle(0, 0, width, height, fill='#15232d', outline='')
        if tracker.origin is None:
            canvas.create_text(width/2, height/2, text='첫 3D 자세 대기', fill='white')
            return
        origin = tracker.origin
        pose = tracker.last
        center = (pose.translation - origin.translation) * 1000
        if overlays is None:
            self.gap()
        elif not self.trail or self.trail[-1] is None or np.linalg.norm(self.trail[-1]-center) > 1:
            self.trail.append(center)
        axes = np.eye(3) * 55
        initial = tracker.box.vertices @ origin.rotation.T * 1000
        current = tracker.box.vertices @ pose.rotation.T * 1000 + center
        # Y points down, as in camera 1. Oblique Z makes depth visible.
        view = np.array([[.85, 0, -.53], [.24, .89, .38]])
        points = [p for p in self.trail if p is not None]
        extent = np.max(np.abs(np.vstack((axes, initial, current, *points)) @ view.T), axis=0)
        scale = min(max(1,width-42)/(2*max(80,extent[0])),
                    max(1,height-60)/(2*max(80,extent[1])))
        def screen(p):
            return np.array([width/2, height/2]) + np.asarray(p) @ view.T * scale
        def line(a, b, **style):
            canvas.create_line(*screen(a), *screen(b), **style)
        for a,b in EDGES:
            line(initial[a],initial[b],fill='#85939d',dash=(2,4))
        previous = None
        for p in self.trail:
            if p is not None and previous is not None:
                line(previous,p,fill='#72c9ff',width=2)
            previous = p
        verified = set()
        if overlays is not None:
            for cam, (_, mask) in zip(tracker.views, overlays):
                verified.update(visible(tracker.box,pose,cam)[2][mask])
        for idx,(a,b) in enumerate(EDGES):
            good = idx in verified
            line(current[a],current[b],fill='#62f797' if good else '#ada68c',
                 width=3 if good else 1,dash=() if good else (5,4))
        for axis,label,color in zip(axes,'XYZ',('#ff8989','#82db98','#6ebaff')):
            line(np.zeros(3),axis,fill=color,width=2,arrow='last')
            canvas.create_text(*screen(axis),text='+'+label,anchor='sw',fill=color)
        caption = '실선 · 검증된 모서리    점선 · 모델    파랑 · 중심 경로' if overlays is not None else '측정 보류 · 마지막으로 확인한 자세'
        canvas.create_text(width/2,15,text=caption,fill='white')
