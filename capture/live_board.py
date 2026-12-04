"""Capture the two unmodified frames whose checkerboard overlays the operator sees."""
import time
from itertools import combinations, product
import tkinter as tk
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from capture.camera_core import CaptureGroup
from capture.calibration_video import CALIBRATION_SKEW_NS, STATIC_BOARD_SKEW_NS
from rig.box_pair import checker_corners


@dataclass(eq=False)
class BoardFrame:
    device: dict
    actual: dict
    last_wall_ns: int
    data: tuple

    def snapshot(self):
        return self.data


def inspect_views(views, *, fast=False):
    return {slot: checker_corners(view.data[0], fast=fast) for slot, view in views.items()}


def store_pair_images(directory, frames, sample):
    folder = Path(directory) / 'captures' / str(time.time_ns())
    folder.mkdir(parents=True)
    sample['images'] = []
    for i, frame in enumerate(frames, 1):
        path = folder / f'camera_{i}.png'
        ok, encoded = cv2.imencode('.png', frame)
        if not ok:
            raise ValueError('보정판 PNG 저장 실패')
        path.write_bytes(encoded.tobytes())
        sample['images'].append(str(path.relative_to(directory)))


def black_frame(frame):
    pixels = frame[::16, ::16]
    return pixels.max() < 12


def _select_views(workers, consumed, now, target_skew_ns, limit_ns, *, subset=False, oldest_before=None):
    slots = sorted(workers)
    if not subset and slots not in ([1,2], [1,2,3]):
        return {}, None
    fresh = [[f for f in workers[i].recent_frames()
              if f[0]>consumed.get(i,0) and 0<=now-f[0]<350_000_000
              and not black_frame(f[3])] for i in slots]
    best = None
    best_key = None
    min_skew = None
    for frames in product(*fresh):
        stamps = [f[0] for f in frames]
        if oldest_before is not None and min(stamps) > oldest_before:
            continue
        skew = max(stamps) - min(stamps)
        min_skew = skew if min_skew is None else min(min_skew, skew)
        if skew > limit_ns:
            continue
        # Prefer the latest tight tuple. Among relaxed candidates choose minimum skew first.
        key = (0, -min(stamps), skew) if skew <= target_skew_ns else (1, skew, -min(stamps))
        if best_key is None or key < best_key:
            best_key, best = key, frames
    if best is None:
        return {}, min_skew/1e6 if min_skew is not None else None
    views = {i:BoardFrame(workers[i].device,dict(workers[i].actual),wall,(frame,seq,stamp,0,'연결됨',''))
             for i,(stamp,seq,wall,frame) in zip(slots,best)}
    stamps = [f[0] for f in best]
    return views, (max(stamps)-min(stamps))/1e6


def synchronized_views(workers, consumed, now, max_skew_ns=40_000_000):
    return _select_views(workers, consumed, now, max_skew_ns, max_skew_ns)[0]


def tracking_view_sets(workers, consumed, now, last_stamp=0, *, max_skew_ns=40_000_000):
    # All participating timestamps move forward, including across a change
    # of the reference camera. Allow the third camera one sync window to arrive.
    after = {slot: max(consumed.get(slot, 0), last_stamp) for slot in workers}
    target = min(40_000_000, max_skew_ns)
    full, _ = _select_views(workers, after, now, target, max_skew_ns)
    if full:
        return [full]
    pairs = []
    for ids in combinations(sorted(workers), 2):
        remaining = [w.snapshot()[2] for s,w in workers.items() if s not in ids]
        cutoff = now-40_000_000 if any(now-t <= 80_000_000 for t in remaining) else None
        pair, _ = _select_views({i: workers[i] for i in ids}, after, now,
                                target, max_skew_ns, subset=True, oldest_before=cutoff)
        if pair:
            stamps = [v.data[2] for v in pair.values()]
            pairs.append((min(stamps), max(stamps)-min(stamps), pair))
    return [p for _,_,p in sorted(pairs, key=lambda item: (-item[0], item[1]))]


def calibration_views(workers, consumed, now):
    """Candidate samples; VideoSampler must establish a stationary board before acceptance."""
    return _select_views(workers, consumed, now, CALIBRATION_SKEW_NS, STATIC_BOARD_SKEW_NS)


class LiveBoardPair:
    def __init__(self, root, devices, size, fps, *, embedded=False):
        self.win = root if embedded else tk.Toplevel(root)
        self.win.title('실시간 체커보드 촬영')
        if not embedded:
            self.win.transient(root)
        self.win.protocol('WM_DELETE_WINDOW', self.close)
        self.devices, self.size, self.fps = devices, size, fps
        self.group = CaptureGroup(history_size=5 if embedded else 0)
        self.missing_since = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.job = self.next_slots = self.result = None
        self.displayed, self.fixed, self.points = {}, {}, {}
        self.photos, self.panels, self.labels = {}, {}, {}
        self.viewport = {}
        self.closing = False
        self.hint = tk.StringVar(value='두 카메라를 여는 중입니다. 두 화면에 판 전체를 보여 주세요.')
        ttk.Label(self.win, textvariable=self.hint, padding=8).pack()
        panels = ttk.Frame(self.win)
        panels.pack(fill='both', expand=True)
        width = min(700, (root.winfo_screenwidth()-90)//2)
        for slot in (1, 2):
            cell = ttk.Frame(panels)
            cell.pack(side='left', fill='both', expand=True)
            self.labels[slot] = ttk.Label(cell, text=f'{slot}번 · 연결 중', padding=6)
            self.labels[slot].pack()
            canvas = tk.Canvas(cell, width=width, height=min(width*9//16,root.winfo_screenheight()//2),
                               background='#111827', highlightthickness=0)
            canvas.pack(fill='both', expand=True)
            self.panels[slot] = canvas
        bar = self.bar = ttk.Frame(self.win, padding=6)
        bar.pack()
        self.shutter = ttk.Button(bar, text='현재 화면 촬영', command=self.capture, state='disabled')
        self.shutter.pack(side='left')
        if not embedded:
            ttk.Button(bar, text='처음부터 다시 보기', command=self.restart).pack(side='left', padx=6)
            ttk.Button(bar, text='닫기', command=self.close).pack(side='left')
            self.win.grab_set()
        self.open_slots((1, 2))
        self.win.after(60, self.tick)

    def open_slots(self, slots):
        self.slots = slots
        self.missing_since = time.monotonic()
        self.group.connect({i:self.devices[i] for i in slots}, self.size, self.fps)

    def switch(self, slots):
        self.displayed.clear()
        self.shutter.configure(state='disabled')
        self.group.disconnect()
        self.next_slots = slots

    def restart(self):
        self.fixed.clear()
        self.points.clear()
        for i, panel in self.panels.items():
            panel.delete('all')
            self.labels[i].configure(text=f'{i}번 · 연결 대기')
        self.hint.set('두 카메라 연결을 다시 확인합니다.')
        self.switch((1, 2))

    def close(self):
        self.closing = True
        self.group.disconnect()
        self.shutter.configure(state='disabled')

    def paint(self, slot, view, points):
        canvas = self.panels[slot]
        frame = view.data[0]
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img.thumbnail((max(2,canvas.winfo_width()), max(2,canvas.winfo_height())), Image.Resampling.BILINEAR)
        self.photos[slot] = ImageTk.PhotoImage(img)
        canvas.delete('all')
        x0 = (canvas.winfo_width()-img.width)//2
        y0 = (canvas.winfo_height()-img.height)//2
        self.viewport[slot] = (x0, y0, img.width/frame.shape[1], img.height/frame.shape[0])
        canvas.create_image(x0,y0,anchor='nw',image=self.photos[slot])
        if points is not None:
            for x,y in points:
                x, y = x0+x*img.width/frame.shape[1], y0+y*img.height/frame.shape[0]
                canvas.create_oval(x-2,y-2,x+2,y+2,fill='#43ff86',outline='#163b29')

    def fresh(self, views):
        return bool(views) and all(time.perf_counter_ns()-v.data[2] < 1_500_000_000
                                   for v in views.values())

    def capture(self):
        if not self.fresh(self.displayed) or self.closing or self.next_slots:
            self.shutter.configure(state='disabled')
            return
        for i,(view, pts) in self.validated.items():
            self.fixed[i], self.points[i] = view, pts.tolist()
            self.labels[i].configure(text=f'{i}번 · 촬영 완료 · 48/48')
        if len(self.fixed) == 2:
            sample = dict(ids=list(range(48)), xy=[self.points[1], self.points[2]])
            self.result = dict(self.fixed), sample
            self.pair_ready()
        else:
            self.hint.set('1번 촬영 완료 · 판을 그대로 두세요. 2번 실시간 영상을 여는 중입니다.')
            self.switch((2,))

    def pair_ready(self):
        self.close()

    def paused(self):
        return False

    def motion_preview(self, views):
        return False

    def board_controls(self):
        pass

    def requires_both(self):
        return False

    def tick(self):
        if self.closing or self.next_slots:
            if self.group.clear_stopped():
                if self.closing:
                    self.pool.shutdown(wait=False, cancel_futures=True)
                    self.win.destroy()
                    return
                if self.job:
                    self.job[1].cancel()
                    self.job = None
                slots, self.next_slots = self.next_slots, None
                self.open_slots(slots)
            self.win.after(60, self.tick)
            return
        if self.paused():
            self.win.after(55, self.tick)
            return
        views = {}
        for i, worker in self.group.workers.items():
            data = worker.snapshot()
            if data[0] is not None and not data[5] and time.perf_counter_ns()-data[2] < 1_000_000_000:
                view = BoardFrame(worker.device, dict(worker.actual), worker.last_wall_ns, data)
                if black_frame(data[0]):
                    self.paint(i, view, None)
                    self.labels[i].configure(text=f'{i}번 · 검은 프레임 수신 · 렌즈와 USB 연결 확인')
                else:
                    views[i] = view
            else:
                self.labels[i].configure(text=f'{i}번 · {data[5] or "영상 수신 대기"}')
        if len(views) == len(self.slots):
            self.missing_since = None
        elif self.missing_since is None:
            self.missing_since = time.monotonic()
        if len(self.slots)==2 and self.missing_since is not None and time.monotonic()-self.missing_since>6:
            if self.requires_both():
                self.hint.set('입체 추적에는 두 영상이 필요합니다. 두 카메라를 다시 연결합니다.')
                self.switch((1,2))
                self.win.after(60,self.tick)
                return
            self.hint.set('두 영상의 동시 수신이 어려워 한 대씩 실시간으로 표시합니다. 먼저 1번을 촬영하세요.')
            self.labels[2].configure(text='2번 · 1번 촬영 후 실시간 연결')
            self.panels[2].delete('all')
            self.switch((1,))
        elif not self.motion_preview(views):
            if self.job and self.job[1].done():
                batch, future = self.job
                self.job = None
                self.displayed.clear()
                try:
                    corners = future.result()
                except cv2.error:
                    corners = {i:None for i in batch}
                for i, view in batch.items():
                    if i not in views:
                        continue
                    pts = corners[i]
                    self.paint(i, view, pts)
                    info = '48/48 · 촬영 가능' if pts is not None else '교점 미검출 · 판 전체와 초점을 확인하세요'
                    self.labels[i].configure(text=f'{i}번 실시간 · {info}')
                if (set(batch)==set(self.slots)==set(views) and self.fresh(batch)
                        and all(p is not None for p in corners.values())):
                    self.displayed = dict(batch)
                    self.validated = {i:(v,corners[i]) for i,v in batch.items()}
            if not self.job and views:
                self.job = views, self.pool.submit(inspect_views, views)
            if set(views)!=set(self.slots) or not self.fresh(self.displayed):
                self.displayed.clear()
            if self.slots == (1, 2) and set(views)=={1,2}:
                self.hint.set('두 카메라 실시간 · 두 화면 모두 녹색 교점이 보이면 판을 멈추고 촬영하세요.')
            elif self.slots == (2,) and 2 in views:
                self.hint.set('1번은 촬영된 사진입니다. 판을 그대로 유지하고 2번을 촬영하세요.')
            self.shutter.configure(state='normal' if self.displayed else 'disabled',
                                   text='두 화면 촬영' if len(self.slots)==2 else f'{self.slots[0]}번 화면 촬영')
            self.board_controls()
        self.win.after(55, self.tick)
