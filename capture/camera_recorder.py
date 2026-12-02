"""Team 7 desktop capture UI. Run with Python; recording starts only on request."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from capture.camera_core import CameraWorker, CaptureGroup, discover
from capture.edge_preview import CANNY, LINES, OBJECT, RAW, EdgePreview
from capture.live_board import LiveBoardPair, store_pair_images
from rig.box_pair import (MIN_PAIRS, PLAIN_BOARD, align_plain_target, detect_pair,
                          pair_info, plain_grid, solve_pair, transfer)
from rig.common import load_json, write_json

BASE = Path(__file__).resolve().parent.parent
PLAIN_LABEL = '일반 체커보드 · 25 mm (8×6 교점)'
CHARUCO_LABEL = 'ChArUco · 25 mm'


def configure_display():
    # Avoid Windows bitmap scaling placing the controls beyond the laptop display.
    if os.name == 'nt':
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    cv2.setNumThreads(2)


class RecorderApp:
    def __init__(self, root, auto_preview=False, auto_stills=False, auto_board=False):
        self.root = root
        self.group = CaptureGroup()
        self.events = queue.Queue()
        self.devices, self.combos, self.canvases, self.card_status = {}, [], [], []
        self.photos, self.last_drawn = {}, {}
        self.filters = EdgePreview()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='edge-preview')
        self.jobs, self.processed, self.regions, self.image_bounds = {}, {}, {}, {}
        self.drag = None
        self.stills = {}
        self.pending_stills = None
        self.mode = tk.StringVar(value=LINES)
        self.pair_dir = BASE / 'outputs' / 'pair_calibration'
        self.pair_path = self.pair_dir / 'active.json'
        self.pair_data = load_json(self.pair_path) if self.pair_path.exists() else {}
        self.auto_pair = tk.BooleanVar(value=bool(self.pair_data.get('rig')))
        self.transfer_job = None
        self.transfer_epoch = 0
        self.rec = None
        self.busy = False
        self.disconnecting = self.closing = False
        self.auto_preview = auto_preview
        self.auto_stills = auto_stills
        self.auto_board = auto_board
        root.title('Team 7 · 체커보드 보정 및 엣지 추적')
        width = min(1180, root.winfo_screenwidth()-60)
        height = min(840, root.winfo_screenheight()-100)
        root.geometry(f'{width}x{height}+20+20')
        root.minsize(min(900, width), min(620, height))
        root.configure(bg='#101827')
        root.protocol('WM_DELETE_WINDOW', self.close)
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TFrame', background='#101827')
        style.configure('TLabel', background='#101827', foreground='#e6edf5', font=('맑은 고딕', 10))
        style.configure('TButton', font=('맑은 고딕', 10), padding=(12, 7))
        style.configure('Title.TLabel', font=('맑은 고딕', 21, 'bold'))
        style.configure('Hint.TLabel', foreground='#99adc7', font=('맑은 고딕', 9))
        style.configure('Card.TFrame', background='#1b283b')
        style.configure('Card.TLabel', background='#1b283b', foreground='#cbd8e8')
        outer = ttk.Frame(root, padding=18)
        outer.pack(fill='both', expand=True)
        ttk.Label(outer, text='멀티 카메라 스튜디오', style='Title.TLabel').pack(anchor='w')
        ttk.Label(outer, text='TEAM 7  /  최대 4대 미리보기 · 전체 녹화 · 프레임 시각 기록',
                  style='Hint.TLabel').pack(anchor='w', pady=(3, 14))
        bar = ttk.Frame(outer)
        bar.pack(fill='x')
        self.scan_button = ttk.Button(bar, text='카메라 새로 찾기', command=self.scan)
        self.scan_button.pack(side='left')
        self.backend = tk.StringVar(value='DirectShow')
        self.backend_combo = ttk.Combobox(bar, textvariable=self.backend, width=12,
                                        values=['DirectShow', 'MSMF'], state='readonly')
        self.backend_combo.pack(side='left', padx=7)
        self.backend_combo.bind('<<ComboboxSelected>>', lambda _: self.scan())
        self.resolution = tk.StringVar(value='1280x720')
        self.res_combo = ttk.Combobox(bar, textvariable=self.resolution, width=12,
                                     values=['640x480', '1280x720', '1920x1080'], state='readonly')
        self.res_combo.pack(side='left', padx=(12, 4))
        self.fps = tk.StringVar(value='30')
        self.fps_combo = ttk.Combobox(bar, textvariable=self.fps, width=4,
                                     values=['15', '30'], state='readonly')
        self.fps_combo.pack(side='left')
        ttk.Label(bar, text=' FPS').pack(side='left')
        self.connect_button = ttk.Button(bar, text='선택 카메라 켜기', command=self.toggle_connection)
        self.connect_button.pack(side='right')
        preview_bar = ttk.Frame(outer)
        preview_bar.pack(fill='x', pady=(6, 0))
        self.still_button = ttk.Button(preview_bar, text='순차 스냅샷', command=self.take_stills)
        self.still_button.pack(side='right')
        ttk.Label(preview_bar, text='미리보기').pack(side='left')
        ttk.Combobox(preview_bar, textvariable=self.mode, values=(RAW, CANNY, LINES, OBJECT),
                     width=21, state='readonly').pack(side='left', padx=6)
        ttk.Label(preview_bar, text='청록: Canny   주황: LSD   ·   SAM 2: 드래그로 선택, 우클릭으로 해제',
                  style='Hint.TLabel').pack(side='left')
        pair_bar = ttk.Frame(outer)
        pair_bar.pack(fill='x', pady=(4, 0))
        saved_meta = self.pair_data.get('meta', {})
        self.board_type = tk.StringVar(value=CHARUCO_LABEL if saved_meta and 'board' not in saved_meta else PLAIN_LABEL)
        ttk.Combobox(pair_bar, textvariable=self.board_type, values=[PLAIN_LABEL, CHARUCO_LABEL],
                     width=30, state='readonly').pack(side='left')
        self.board_button = ttk.Button(pair_bar, text='실시간 보정 촬영', command=lambda: self.take_stills(board_pair=True))
        self.board_button.pack(side='left', padx=3)
        self.solve_button = ttk.Button(pair_bar, text='보정 계산', command=self.solve_calibration)
        self.solve_button.pack(side='left')
        self.new_button = ttk.Button(pair_bar, text='새 보정', command=self.reset_calibration)
        self.new_button.pack(side='left', padx=3)
        ttk.Checkbutton(pair_bar, text='정지 화면 1 → 2 자동 선택', variable=self.auto_pair,
                        command=self.pair_option_changed).pack(side='left')
        self.pair_status = ttk.Label(pair_bar)
        self.pair_status.pack(side='right')
        self.show_pair_count()
        grid = ttk.Frame(outer)
        grid.pack(fill='both', expand=True, pady=12)
        for i in range(2):
            grid.columnconfigure(i, weight=1, uniform='camera')
            grid.rowconfigure(i, weight=1, uniform='camera')
        for i in range(4):
            card = ttk.Frame(grid, padding=10, style='Card.TFrame')
            card.grid(row=i//2, column=i%2, sticky='nsew', padx=4, pady=4)
            ttk.Label(card, text=f'CAMERA {i+1:02d}', style='Card.TLabel').pack(anchor='w')
            combo = ttk.Combobox(card, state='readonly', values=['사용 안 함'])
            combo.set('사용 안 함')
            combo.pack(fill='x', pady=5)
            self.combos.append(combo)
            canvas = tk.Canvas(card, bg='#0a111e', highlightthickness=0, width=360, height=140)
            canvas.pack(fill='both', expand=True)
            self.canvases.append(canvas)
            canvas.bind('<ButtonPress-1>', lambda e, slot=i: self.begin_region(slot, e))
            canvas.bind('<B1-Motion>', lambda e, slot=i: self.move_region(slot, e))
            canvas.bind('<ButtonRelease-1>', lambda e, slot=i: self.end_region(slot, e))
            canvas.bind('<Button-3>', lambda e, slot=i: self.clear_region(slot))
            status = ttk.Label(card, text='카메라를 선택하세요', style='Card.TLabel')
            canvas.pack_forget()
            status.pack(side='bottom', anchor='w', pady=(5, 0))
            canvas.pack(fill='both', expand=True)
            self.card_status.append(status)
        location = ttk.Frame(outer)
        location.pack(fill='x')
        self.output = tk.StringVar(value=str(BASE / 'recordings'))
        ttk.Label(location, text='저장 폴더 ').pack(side='left')
        self.path_entry = ttk.Entry(location, textvariable=self.output)
        self.path_entry.pack(side='left', fill='x', expand=True)
        self.browse_button = ttk.Button(location, text='변경', command=self.choose_folder)
        self.browse_button.pack(side='left', padx=5)
        ttk.Button(location, text='폴더 열기', command=self.open_folder).pack(side='left')
        notes = ttk.Frame(outer)
        notes.pack(fill='x', pady=7)
        ttk.Label(notes, text='촬영 메모 ').pack(side='left')
        self.note = tk.StringVar()
        self.note_entry = ttk.Entry(notes, textvariable=self.note)
        self.note_entry.pack(side='left', fill='x', expand=True)
        controls = ttk.Frame(outer)
        controls.pack(fill='x', pady=(4, 5))
        self.record_button = tk.Button(controls, text='●  전체 녹화 시작', command=self.toggle_record,
                                      bg='#dd435c', fg='white', activebackground='#ef5b73',
                                      activeforeground='white', disabledforeground='#a9a9a9',
                                      font=('맑은 고딕', 14, 'bold'), relief='flat', padx=22, pady=9)
        self.record_button.pack(side='left')
        self.timer = ttk.Label(controls, text='00:00', font=('Consolas', 24, 'bold'))
        self.timer.pack(side='left', padx=18)
        self.status = tk.StringVar(value='카메라 목록을 확인하고 있습니다.')
        status_label = ttk.Label(outer, textvariable=self.status, wraplength=width-50)
        hint_label = ttk.Label(outer, style='Hint.TLabel', text='영상은 카메라별 AVI로 저장됩니다. USB 카메라의 정확한 시점 정렬에는 공통 점멸 신호와 CSV 시각을 함께 사용하세요.',
                               wraplength=width-50)
        # Reserve bottom controls before assigning the remaining space to previews.
        # This keeps the record button visible on smaller/high-DPI laptop screens.
        for widget in [grid, location, notes, controls]:
            widget.pack_forget()
        hint_label.pack(side='bottom', fill='x')
        status_label.pack(side='bottom', fill='x', pady=5)
        controls.pack(side='bottom', fill='x', pady=(4, 5))
        notes.pack(side='bottom', fill='x', pady=7)
        location.pack(side='bottom', fill='x')
        grid.pack(fill='both', expand=True, pady=8)
        root.after(100, self.scan)
        root.after(50, self.tick)

    def task(self, kind, fn):
        self.busy = True
        def work():
            try:
                self.events.put((kind, fn(), None))
            except Exception as exc:
                self.events.put((kind, None, str(exc)))
        threading.Thread(target=work, daemon=True).start()

    def scan(self):
        if self.busy or self.group.workers:
            return
        self.status.set('연결된 카메라를 찾는 중…')
        backend = cv2.CAP_DSHOW if self.backend.get() == 'DirectShow' else cv2.CAP_MSMF
        self.task('scan', lambda: discover(backend))

    def toggle_connection(self):
        if self.busy or self.rec or self.disconnecting:
            return
        if self.group.workers:
            self.group.disconnect()
            self.disconnecting = True
            self.status.set('카메라 연결을 해제하는 중…')
            return
        selected = {i+1: self.devices[c.get()] for i, c in enumerate(self.combos) if c.get() in self.devices}
        try:
            size = tuple(map(int, self.resolution.get().split('x')))
            self.group.connect(selected, size, int(self.fps.get()))
            self.transfer_epoch += 1
            self.stills.clear()
            self.photos.clear()
            self.last_drawn.clear()
            self.processed.clear()
            self.regions.clear()
            self.image_bounds.clear()
            self.drag = None
            self.status.set('카메라 연결 중… 모든 선택 화면이 준비되면 녹화할 수 있습니다.')
        except Exception as exc:
            messagebox.showerror('카메라 연결', str(exc), parent=self.root)

    def take_stills(self, board_pair=False):
        if self.busy or self.rec or self.disconnecting or self.closing:
            return
        selected = {i+1: self.devices[c.get()] for i, c in enumerate(self.combos) if c.get() in self.devices}
        if not selected or len({d['path'] for d in selected.values()}) != len(selected):
            self.status.set('각 슬롯에 서로 다른 카메라를 선택하세요.')
            return
        if board_pair:
            if not {1, 2}.issubset(selected):
                self.status.set('보정할 카메라를 1번과 2번 슬롯에 지정하세요.')
                return
            selected = {i:selected[i] for i in (1,2)}
            pattern = PLAIN_BOARD if self.board_type.get() == PLAIN_LABEL else None
            if self.pair_data and pattern != self.pair_data['meta'].get('board'):
                self.status.set('보정판 종류가 달라졌습니다. [새 보정]을 눌러 이전 세션을 보관하세요.')
                return
        self.pending_stills = (selected, tuple(map(int, self.resolution.get().split('x'))),
                               int(self.fps.get()), board_pair, pattern if board_pair else None)
        if self.group.workers:
            self.group.disconnect()
            self.disconnecting = True
        self.status.set('순차 촬영 중 · 물체와 카메라를 고정하세요.')

    def show_pair_count(self):
        count = len(self.pair_data.get('samples', []))
        rig = self.pair_data.get('rig')
        self.pair_status.configure(text=f'검증 {max(rig["held_out_rms_px"]):.2f} px' if rig
                                   else f'보정 사진 {count} / {MIN_PAIRS}쌍')

    def save_pair_data(self, data):
        write_json(self.pair_path, data)
        self.pair_data = data
        self.show_pair_count()

    def reset_calibration(self):
        if self.busy or self.rec or self.disconnecting or self.closing:
            return
        if self.pair_data:
            write_json(self.pair_dir / f'archive_{time.time_ns()}.json', self.pair_data)
        self.save_pair_data({})
        self.clear_region(0)
        self.auto_pair.set(False)
        self.status.set('새 보정 · 카메라를 고정하고 [실시간 보정 촬영]을 누르세요.')

    def solve_calibration(self):
        if len(self.pair_data.get('samples', [])) < MIN_PAIRS:
            self.status.set(f'서로 다른 보정판 자세가 {MIN_PAIRS}쌍 이상 필요합니다.')
            return
        self.task('pair_solve', lambda: solve_pair(self.pair_data['samples'], self.pair_data['meta']))

    def capture_board(self, selected, size, fps, pattern):
        stills = self.capture_stills(selected, size, fps)
        frames, meta = pair_info(stills)
        if pattern:
            meta['board'] = pattern
        if self.pair_data and meta != self.pair_data['meta']:
            raise ValueError('장치 순서 또는 해상도가 달라졌습니다. [새 보정]을 누르세요.')
        return stills, meta, detect_pair(frames, pattern)

    def confirm_checker_corner(self, frames, sample):
        dialog = tk.Toplevel(self.root)
        dialog.title('일반 체커보드 · 교점 방향 맞추기')
        dialog.transient(self.root)
        ttk.Label(dialog, text='왼쪽 1번 사진의 노란 원을 찾고, 오른쪽 2번 사진에서 같은 실제 교점의 파란 원을 클릭하세요.',
                  padding=10).pack()
        panel = ttk.Frame(dialog)
        panel.pack()
        chosen = []
        images = []
        max_width = min(600, (dialog.winfo_screenwidth()-80)//2)
        for cam, frame in enumerate(frames):
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img.thumbnail((max_width, dialog.winfo_screenheight()//2), Image.Resampling.LANCZOS)
            images.append(ImageTk.PhotoImage(img))
            canvas = tk.Canvas(panel, width=img.width, height=img.height, highlightthickness=0)
            canvas.pack(side='left')
            canvas.create_image(0, 0, anchor='nw', image=images[-1])
            grid = plain_grid(sample['xy'][cam])
            corners = [(0, 0)] if cam == 0 else [(0, 0), (0, -1), (-1, 0), (-1, -1)]
            color = '#ffdc31' if cam == 0 else '#29dfff'
            targets = {}
            for corner in corners:
                x, y = grid[corner] * [img.width/frame.shape[1], img.height/frame.shape[0]]
                canvas.create_oval(x-9, y-9, x+9, y+9, outline=color, width=3)
                targets[corner] = (x, y)
            if cam == 1:
                def clicked(event):
                    hits = [c for c, (x, y) in targets.items() if (event.x-x)**2 + (event.y-y)**2 <= 12**2]
                    if len(hits) == 1:
                        chosen.append(hits[0])
                        dialog.destroy()
                canvas.bind('<Button-1>', clicked)
        ttk.Button(dialog, text='이 쌍 건너뛰기', command=dialog.destroy).pack(pady=6)
        dialog.grab_set()
        self.root.wait_window(dialog)
        if chosen:
            sample['xy'][1] = align_plain_target(sample['xy'][1], chosen[0])
        return bool(chosen)

    def store_board_pair(self, stills, meta, sample):
        frames, _ = pair_info(stills)
        store_pair_images(self.pair_dir, frames, sample)
        return stills, meta, sample

    def pair_option_changed(self):
        self.transfer_epoch += 1
        self.regions.pop(1, None)
        self.processed.pop(1, None)
        if self.auto_pair.get() and 0 in self.regions:
            self.request_transfer()

    def request_transfer(self):
        self.transfer_epoch += 1
        self.regions.pop(1, None)
        self.processed.pop(1, None)
        self.draw_region(1)
        rig = self.pair_data.get('rig')
        if not rig:
            self.status.set('1 → 2 자동 선택에는 두 카메라 보정이 필요합니다.')
            return
        try:
            frames, meta = pair_info(self.stills)
            if any(self.devices.get(self.combos[i].get()) != self.stills[i+1].device for i in (0,1)):
                raise ValueError('선택한 카메라로 [순차 스냅샷]을 새로 촬영하세요.')
            if any(meta[k] != rig[k] for k in meta):
                raise ValueError('보정 당시의 장치 순서와 해상도를 사용하세요.')
        except ValueError as exc:
            self.status.set(f'정지 화면 연결 · {exc}')
            return
        if self.transfer_job:
            self.transfer_job[-1].cancel()
        self.transfer_job = (self.transfer_epoch, tuple(meta['devices']),
                             self.pool.submit(transfer, self.filters, frames, self.regions[0], rig))
        self.status.set('1번에서 선택한 상자를 2번 정지 화면에서 찾는 중…')

    @staticmethod
    def capture_stills(selected, size, fps):
        result = {}
        for slot, device in selected.items():
            worker = CameraWorker(slot, device, size, fps, lambda *args: None)
            worker.start()
            try:
                deadline = time.monotonic() + 5
                while worker.is_alive() and worker.snapshot()[1] < 5 and time.monotonic() < deadline:
                    time.sleep(.04)
            finally:
                worker.stop_event.set()
                worker.join(timeout=5)
            if worker.is_alive():
                raise RuntimeError(f'카메라 {slot} 해제 지연 · 다시 촬영하세요.')
            result[slot] = worker
        return result

    def toggle_record(self):
        if self.busy:
            return
        if self.rec:
            if not self.rec.stop_event.is_set():
                self.group.stop_recording()
                self.status.set('녹화 종료 · 남은 프레임과 파일 정보를 저장하는 중…')
            return
        directory, fps, note = self.output.get(), int(self.fps.get()), self.note.get()
        self.status.set('카메라별 녹화 파일을 준비하는 중…')
        self.task('record', lambda: self.group.start_recording(directory, fps, note))

    def choose_folder(self):
        path = filedialog.askdirectory(initialdir=self.output.get(), parent=self.root)
        if path:
            self.output.set(path)

    def open_folder(self):
        try:
            path = Path(self.output.get())
            path.mkdir(parents=True, exist_ok=True)
            os.startfile(str(path))
        except Exception as exc:
            messagebox.showerror('폴더 열기', str(exc), parent=self.root)

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.status.set('녹화 파일을 마무리하고 카메라 연결을 해제합니다…')

    def point_in_image(self, slot, event):
        x, y, w, h = self.image_bounds[slot]
        return (max(0., min(1., (event.x-x)/w)), max(0., min(1., (event.y-y)/h)))

    def begin_region(self, slot, event):
        if self.mode.get() != OBJECT or slot not in self.image_bounds:
            return
        x, y, w, h = self.image_bounds[slot]
        if x <= event.x <= x+w and y <= event.y <= y+h:
            point = self.point_in_image(slot, event)
            self.drag = slot, point, point

    def move_region(self, slot, event):
        if self.drag and self.drag[0] == slot and slot in self.image_bounds:
            self.drag = slot, self.drag[1], self.point_in_image(slot, event)
            self.draw_region(slot)

    def end_region(self, slot, event):
        if self.drag and self.drag[0] == slot and slot in self.image_bounds:
            a, b = self.drag[1], self.point_in_image(slot, event)
            if abs(a[0]-b[0]) > .015 and abs(a[1]-b[1]) > .015:
                self.regions[slot] = min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])
                self.processed.pop(slot, None)
                if slot == 0 and self.auto_pair.get():
                    self.request_transfer()
                elif slot == 1:
                    self.transfer_epoch += 1
        self.drag = None
        self.draw_region(slot)

    def clear_region(self, slot):
        self.transfer_epoch += 1
        if slot == 0 and self.auto_pair.get():
            self.regions.pop(1, None)
            self.processed.pop(1, None)
            self.draw_region(1)
        self.drag = None
        self.regions.pop(slot, None)
        self.processed.pop(slot, None)
        self.draw_region(slot)

    def draw_region(self, slot):
        canvas = self.canvases[slot]
        canvas.delete('region')
        if self.mode.get() != OBJECT or slot not in self.image_bounds:
            return
        box = self.regions.get(slot)
        if self.drag and self.drag[0] == slot:
            box = (*self.drag[1], *self.drag[2])
        if box:
            x, y, w, h = self.image_bounds[slot]
            canvas.create_rectangle(x+box[0]*w, y+box[1]*h, x+box[2]*w, y+box[3]*h,
                                    outline='#f4e86b', dash=(4, 3), tags='region')

    def preview_frame(self, slot, worker, frame, seq):
        mode = self.mode.get()
        region = self.regions.get(slot) if mode == OBJECT else None
        key = worker, mode, region
        job = self.jobs.get(slot)
        if job and job[2].done():
            old_key, old_seq, future = self.jobs.pop(slot)
            if old_key == key and not future.cancelled():
                try:
                    pixels, detail = future.result()
                    self.processed[slot] = key, old_seq, pixels, detail
                except Exception as exc:
                    self.processed[slot] = key, old_seq, None, f'처리 오류 · {exc}'
        if mode == RAW or (mode == OBJECT and region is None):
            return frame, (mode, seq), '물체를 드래그해 선택' if mode == OBJECT else ''
        previous = self.processed.get(slot)
        if previous and previous[0] != key:
            previous = None
        if (not self.closing and slot not in self.jobs
                and (previous is None or (previous[1] != seq and previous[2] is not None))):
            self.jobs[slot] = key, seq, self.pool.submit(self.filters.render, frame, mode, region)
        if previous and previous[2] is not None:
            return previous[2], (mode, region, previous[1]), previous[3]
        return frame, ('unprocessed', mode, region, seq), previous[3] if previous else '처리 준비 중'

    def handle_events(self):
        while True:
            try:
                kind, result, error = self.events.get_nowait()
            except queue.Empty:
                return
            self.busy = False
            if error:
                self.status.set(error)
                if not self.closing:
                    messagebox.showerror('작업 실패', error, parent=self.root)
                continue
            if kind == 'scan':
                self.devices = {f"[{d['index']}] {d['name']}": d for d in result}
                values = ['사용 안 함'] + list(self.devices)
                # Prefer the external cameras present on this laptop. Device identity
                # is still preserved in session.json; indices may change after reconnect.
                preferred = [k for k, d in self.devices.items()
                             if not any(s in d['name'].lower() for s in ('ativ', 'integrated', 'built-in', 'virtual', 'obs'))]
                if not preferred:
                    preferred = list(self.devices)
                for i, combo in enumerate(self.combos):
                    combo.configure(values=values)
                    combo.set(preferred[i] if i < min(4, len(preferred)) else '사용 안 함')
                self.status.set(f'{len(result)}대 발견 · 사용할 카메라를 선택하고 [선택 카메라 켜기]를 누르세요.')
                if self.auto_board and result and not self.closing:
                    self.auto_board = False
                    self.take_stills(board_pair=True)
                elif self.auto_stills and result and not self.closing:
                    self.auto_stills = False
                    self.take_stills()
                elif self.auto_preview and result and not self.closing:
                    self.auto_preview = False
                    self.toggle_connection()
            elif kind == 'record':
                self.rec = result
                self.status.set(f'녹화 중 · {result.folder.name}')
            elif kind == 'stills':
                self.stills = result
                self.status.set('순차 정지 화면 · 다시 촬영하려면 [순차 스냅샷], 실시간으로 보려면 [선택 카메라 켜기]')
            elif kind == 'board_pair':
                self.stills, meta, sample = result
                if self.closing:
                    continue
                frames, _ = pair_info(self.stills)
                if meta.get('board') and not self.confirm_checker_corner(frames, sample):
                    self.status.set('교점 확인을 취소했습니다. 다음 자세에서 다시 촬영하세요.')
                    continue
                self.task('pair_saved', lambda args=result: self.store_board_pair(*args))
            elif kind == 'pair_saved':
                self.stills, meta, sample = result
                samples = self.pair_data.get('samples', []) + [sample]
                self.save_pair_data(dict(meta=meta, samples=samples))
                self.status.set(f'{len(samples)}쌍 확보 · 판 위치와 기울기를 바꿔 촬영하거나 [보정 계산]을 누르세요.')
            elif kind == 'pair_solve':
                self.save_pair_data({**self.pair_data, 'rig': result})
                self.auto_pair.set(True)
                self.mode.set(OBJECT)
                self.status.set('보정 완료 · 판을 치우고 상자를 놓은 뒤 [순차 스냅샷] → 1번 상자 드래그')

    def tick(self):
        self.handle_events()
        if self.transfer_job and self.transfer_job[-1].done():
            epoch, paths, future = self.transfer_job
            self.transfer_job = None
            selected = tuple(self.devices.get(self.combos[i].get(), {}).get('path') for i in (0,1))
            if (epoch == self.transfer_epoch and paths == selected and self.mode.get() == OBJECT
                    and self.auto_pair.get() and not self.closing):
                try:
                    self.regions[1] = future.result()
                    self.status.set('2번 상자 후보 확인 · 주황색 선분과 실제 상자 경계를 대조하세요.')
                except Exception as exc:
                    self.status.set(f'2번 자동 선택 보류 · {exc}')
        now = time.perf_counter_ns()
        if self.rec:
            elapsed = ((self.rec.stop_ns or now)-self.rec.start_ns)/1e9
            self.timer.configure(text=f'{int(elapsed)//60:02d}:{int(elapsed)%60:02d}')
            if not self.rec.stop_event.is_set():
                bad = [(s, w) for s, w in self.group.workers.items()
                       if w.snapshot()[5] or now-w.snapshot()[2] > 5_000_000_000]
                if self.rec.error or bad:
                    if bad:
                        self.rec.error = self.rec.error or f'카메라 {bad[0][0]} 영상 수신 중단'
                    self.group.stop_recording()
            if self.rec.done.is_set():
                rec = self.rec
                self.group.stop_recording()
                self.rec = None
                drops = sum(rec.dropped.values())
                self.status.set(f"{'오류로 종료: '+rec.error if rec.error else '저장 완료'} · "
                                f'{sum(rec.counts.values())} 프레임 · 저장 대기열 누락 {drops} · {rec.folder.name}')
                if rec.error and not self.closing:
                    messagebox.showerror('녹화 오류', rec.error, parent=self.root)
        if self.closing and not self.busy:
            if self.group.recording:
                self.group.stop_recording()
            self.group.disconnect()
            if self.group.clear_stopped() and self.rec is None:
                self.root.destroy()
                return
        if self.disconnecting and self.group.clear_stopped():
            self.disconnecting = False
            self.status.set('카메라 연결을 해제했습니다.')
        if self.pending_stills and not self.disconnecting and not self.closing:
            *params, board_pair, pattern = self.pending_stills
            self.pending_stills = None
            self.stills.clear()
            self.regions.clear()
            self.image_bounds.clear()
            self.last_drawn.clear()
            self.drag = None
            self.status.set('순차 촬영 중 · 카메라를 한 대씩 여는 중입니다.')
            self.transfer_epoch += 1
            if board_pair and pattern == PLAIN_BOARD:
                live = LiveBoardPair(self.root, *params)
                self.root.wait_window(live.win)
                if live.result:
                    stills, sample = live.result
                    try:
                        _, meta = pair_info(stills)
                        meta['board'] = pattern
                        if self.pair_data and meta != self.pair_data['meta']:
                            raise ValueError('장치 순서 또는 해상도가 달라졌습니다. [새 보정]을 누르세요.')
                        self.events.put(('board_pair', (stills, meta, sample), None))
                        self.busy = True
                    except ValueError as exc:
                        self.status.set(str(exc))
                else:
                    self.status.set('보정 촬영을 닫았습니다. [실시간 보정 촬영]으로 다시 열 수 있습니다.')
            elif board_pair:
                self.task('board_pair', lambda: self.capture_board(*params, pattern))
            else:
                self.task('stills', lambda: self.capture_stills(*params))
        for i, canvas in enumerate(self.canvases):
            worker = self.group.workers.get(i+1)
            still = self.stills.get(i+1)
            if still and self.devices.get(self.combos[i].get()) != still.device:
                still = None
            worker = worker or still
            cw, ch = max(canvas.winfo_width(), 1), max(canvas.winfo_height(), 1)
            if worker:
                frame, seq, stamp, rate, state, error = worker.snapshot()
                stalled = not still and stamp and now-stamp > 2_000_000_000
                frames = (f' · 저장 {self.rec.counts.get(i+1, 0)} / 누락 {self.rec.dropped.get(i+1, 0)}'
                          if self.rec else '')
                size = worker.actual.get('size_px', ['-', '-'])
                text = error or f'{"수신 지연" if stalled else state} · {size[0]}×{size[1]} · {rate:.1f} fps{frames}'
                if still:
                    if frame is None:
                        text = error or '순차 촬영 실패'
                    else:
                        captured_at = time.strftime('%H:%M:%S', time.localtime(worker.last_wall_ns / 1e9))
                        text = f'순차 정지 화면 · {captured_at} · {size[0]}×{size[1]}'
                display_key = seq
                if frame is not None:
                    frame, display_key, detail = self.preview_frame(i, worker, frame, seq)
                    if detail:
                        text += ' · ' + detail
                self.card_status[i].configure(text=text)
                key = worker, display_key, cw, ch, bool(stalled)
                if frame is not None and self.last_drawn.get(i) != key:
                    scale = min(cw/frame.shape[1], ch/frame.shape[0])
                    small = cv2.resize(frame, (max(1, int(frame.shape[1]*scale)), max(1, int(frame.shape[0]*scale))))
                    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                    picture = Image.fromarray(rgb)
                    picture.thumbnail((cw, ch), Image.Resampling.BILINEAR)
                    self.photos[i] = ImageTk.PhotoImage(picture)
                    canvas.delete('all')
                    canvas.create_image(cw//2, ch//2, image=self.photos[i])
                    pw, ph = picture.size
                    self.image_bounds[i] = cw//2-pw//2, ch//2-ph//2, pw, ph
                    self.draw_region(i)
                    if stalled:
                        canvas.create_text(cw//2, 20, text='수신 지연 — 마지막 프레임', fill='#ffbb66')
                    self.last_drawn[i] = key
                elif frame is None:
                    self.image_bounds.pop(i, None)
                    canvas.delete('all')
                    canvas.create_text(cw//2, ch//2, text='연결 실패' if error or still else '연결 확인 중…', fill='#8da6c4')
            else:
                self.image_bounds.pop(i, None)
                canvas.delete('all')
                canvas.create_text(cw//2, ch//2, text=f'CAMERA {i+1:02d}\n사용할 카메라를 선택하세요',
                                   fill='#647c9a', justify='center', font=('맑은 고딕', 12))
                self.card_status[i].configure(text='대기')
        connected = bool(self.group.workers)
        blocked = self.busy or self.closing or self.disconnecting
        self.still_button.configure(state='disabled' if blocked or self.rec else 'normal')
        for button in (self.board_button, self.solve_button, self.new_button):
            button.configure(state='disabled' if blocked or self.rec else 'normal')
        for widget in [self.scan_button, self.backend_combo, self.res_combo, self.fps_combo, *self.combos]:
            widget.configure(state='disabled' if connected or blocked else ('readonly' if isinstance(widget, ttk.Combobox) else 'normal'))
        self.connect_button.configure(text='카메라 끄기' if connected else '선택 카메라 켜기',
                                      state='disabled' if blocked or self.rec else 'normal')
        self.record_button.configure(text='■  전체 녹화 종료' if self.rec else '●  전체 녹화 시작',
                                     bg='#354968' if self.rec else '#dd435c',
                                     state='disabled' if blocked or (self.rec and self.rec.stop_event.is_set())
                                     or (not self.rec and not self.group.ready()) else 'normal')
        for widget in [self.path_entry, self.browse_button, self.note_entry]:
            widget.configure(state='disabled' if self.rec or blocked else 'normal')
        self.root.after(80, self.tick)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument('--preview', action='store_true', help='Open selected cameras after discovery; do not record.')
    startup.add_argument('--snapshots', action='store_true', help='Capture one still per camera sequentially.')
    startup.add_argument('--board-live', action='store_true', help='Open the live calibration view after discovery.')
    args = parser.parse_args()
    configure_display()
    root = tk.Tk()
    RecorderApp(root, args.preview, args.snapshots, args.board_live)
    root.mainloop()


if __name__ == '__main__':
    main()
