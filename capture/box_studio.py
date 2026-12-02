"""Two-camera checkerboard calibration and box displacement in one window."""
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox

import cv2
import numpy as np

from capture.camera_core import Recording, discover
from capture.calibration_video import VideoSampler, solve_recorded
from capture.camera_recorder import configure_display
from capture.edge_preview import EdgePreview
from capture.wireframe import Wireframe
from capture.motion_take import MotionTake
from PIL import Image, ImageTk
from capture.live_board import BoardFrame, LiveBoardPair, black_frame, store_pair_images
from rig.box_motion import TrackingGap
from rig.live_cuboid import CuboidMotion, table_heading
from rig.turn_counter import TurnCounter
from rig.box_pair import MIN_PAIRS, PLAIN_BOARD, align_plain_target, pair_info, plain_grid
from rig.common import load_json, write_json

DIRECTORY = Path(__file__).resolve().parents[1] / 'outputs' / 'pair_calibration'
ENDS = [(0,0),(0,-1),(-1,0),(-1,-1)]


def synchronized_views(workers, consumed, now):
    if set(workers)!={1,2}:
        return {}
    fresh = [[f for f in workers[i].recent_frames()
              if f[0]>consumed.get(i,0) and 0<=now-f[0]<350_000_000] for i in (1,2)]
    pairs = [(a,b) for a in fresh[0] for b in fresh[1] if abs(a[0]-b[0])<=40_000_000]
    pairs.sort(key=lambda p:(min(p[0][0],p[1][0]),-abs(p[0][0]-p[1][0])),reverse=True)
    for pair in pairs:
        if all(not black_frame(f[3]) for f in pair):
            return {i:BoardFrame(workers[i].device,dict(workers[i].actual),wall,
                                 (frame,seq,stamp,0,'연결됨',''))
                    for i,(stamp,seq,wall,frame) in enumerate(pair,1)}
    return {}


class BoxStudio(LiveBoardPair):
    def __init__(self, root, devices, directory, session):
        self.directory, self.session = directory, session
        self.path = directory / 'active.json'
        self.stage = 'board'
        self.work = self.motion_job = self.tracker = None
        self.video = self.finishing = None
        self.video_stamps = {}
        self.sampler = VideoSampler()
        self.sample_key = None
        self.video_hint = ''
        self.last_views = {}
        self.clicks = []
        self.face_view = None
        self.last_seq = None
        meta = session.get('meta', {})
        self.heading = tk.StringVar()
        self.counter = TurnCounter()
        self.used_stamps = {}
        self.edge_experiment = True
        self.take = self.saving = self.chart_window = None
        self.last_chart = None
        self.exit_requested = False
        self.last_pose_stamp = 0
        self.scene = Wireframe()
        self.turn_message = tk.StringVar()
        self.heading_label = ttk.Label(root, textvariable=self.heading, font=('맑은 고딕',16,'bold'), padding=8)
        self.heading_label.pack()
        self.turn_label = ttk.Label(root,textvariable=self.turn_message,font=('맑은 고딕',14,'bold'))
        super().__init__(root, devices, tuple(meta.get('size',[1280,720])), 30, embedded=True)
        root.title('QuadPose · 보정과 상자 이동')
        self.secondary = ttk.Button(self.bar, command=self.secondary_action)
        self.secondary.pack(side='left', padx=6)
        self.mode_button = ttk.Button(self.bar,command=self.toggle_mode)
        self.take_bar = ttk.Frame(root)
        self.record_button = ttk.Button(self.take_bar,text='이동 녹화 시작',command=self.toggle_take)
        self.record_button.pack(side='left',padx=5)
        self.plot_button = ttk.Button(self.take_bar,text='최근 결과 그래프',command=self.open_chart)
        self.plot_button.pack(side='left',padx=5)
        self.take_status = ttk.Label(self.take_bar,text='면 선택 후 녹화를 시작하세요.')
        self.take_status.pack(side='left',padx=6)
        charts = (directory.parent/'motion_takes').glob('*/motion_result.png')
        self.last_chart = max(charts,key=lambda p:p.parent.name,default=None)
        self.plot_button.configure(state='normal' if self.last_chart else 'disabled')
        for i, canvas in self.panels.items():
            canvas.bind('<Button-1>', lambda event,i=i:self.click(i,event))
        paths = [devices[i]['path'] for i in (1,2)]
        if meta and (meta.get('board') != PLAIN_BOARD or meta['devices'] != paths):
            self.stage = 'incompatible'
            self.heading.set('카메라 연결 변경 · 새 영상 보정')
            self.hint.set('시작하면 이전 촬영 자료를 보관하고 현재 카메라로 보정합니다.')
            self.shutter.configure(text='현재 연결로 영상 보정 시작',state='normal',command=self.start_new_video)
            self.secondary.pack_forget()
        elif session.get('rig'):
            self.begin_motion()
        elif len(session.get('samples',[])) >= MIN_PAIRS:
            self.fit()
        else:
            self.board_title()

    def board_title(self, note=''):
        n = len(self.session.get('samples', []))
        self.heading.set(f'체커보드 보정   {n} / {MIN_PAIRS}쌍' + (f'   ·   {note}' if note else ''))
        self.secondary.configure(text='새 보정' if n else '카메라 다시 연결', state='normal')

    def start_video(self):
        if self.video or self.stage!='board' or self.finishing and not self.finishing.done.is_set():
            return
        cameras = {i:dict(device=d,actual=dict(size_px=list(self.size)),encoding_fps=15)
                   for i,d in self.devices.items()}
        try:
            rec = Recording(self.directory/'videos',cameras,15,'체커보드 자동 보정 · UI에서 수신한 프레임과 시각')
            rec.begin()
        except (RuntimeError,OSError,cv2.error) as exc:
            self.heading.set(str(exc))
            return
        self.video = rec
        self.video_stamps.clear()
        self.sampler = VideoSampler()
        self.sample_key = None
        self.video_hint = '판을 화면 안에서 천천히 옮기고 앞뒤·좌우로 기울이세요.'
        self.secondary.configure(state='disabled')

    def start_new_video(self):
        try:
            write_json(self.directory/f'archive_{time.time_ns()}.json',self.session)
            self.persist({})
        except (ValueError,OSError) as exc:
            self.hint.set(str(exc))
            return
        self.secondary.pack(side='left',padx=6)
        self.clear_pair()
        self.board_title()
        self.start_video()

    def stop_video(self):
        if self.video:
            self.video.finish()
            self.finishing, self.video = self.video, None
            self.sampler.reset_pose()
        if self.stage=='board':
            self.clear_pair()
            self.board_title('촬영 중지 · 저장된 자세에서 이어갈 수 있습니다')

    def close(self):
        self.exit_requested = True
        if self.take:
            self.stop_take()
        if self.saving:
            self.win.after(100,self.close)
            return
        if self.video:
            self.video.finish()
            self.finishing,self.video = self.video,None
        if self.finishing and not self.finishing.done.is_set():
            self.win.after(80,self.close)
            return
        super().close()

    def board_controls(self):
        if self.stage!='board':
            return
        if not self.video:
            self.shutter.configure(text='영상 보정 시작',state='normal',command=self.start_video)
            self.hint.set('체커보드 전체가 보이게 놓고 한 번만 시작하세요.')
            return
        self.shutter.configure(text='촬영 중지',state='normal',command=self.stop_video)
        self.secondary.configure(state='disabled')
        self.hint.set(self.video_hint)
        if self.video.error:
            reason = self.video.error
            self.stop_video()
            self.board_title(reason)
            return
        if not self.displayed:
            self.sampler.anchor.clear()
            self.hint.set('판을 고정하고 전체 48개 교점이 보이도록 하세요.' if self.sampler.first
                          else '두 화면의 교점을 찾는 중입니다. 판 전체를 보여 주세요.')
            return
        key = tuple((i,v.data[2]) for i,v in self.displayed.items())
        if key==self.sample_key or any(stamp<self.video.start_ns for _,stamp in key):
            return
        self.sample_key = key
        action, value = self.sampler.select(self.validated,self.session.get('samples',[]))
        if action=='accept':
            stills = {i:v for i,(v,_) in value.items()}
            sample = dict(ids=list(range(48)), xy=[value[i][1].tolist() for i in (1,2)],
                          auto_order=True,video_session=str(self.video.folder.relative_to(self.directory)),
                          host_monotonic_ns=[stills[i].data[2] for i in (1,2)])
            self.result = stills,sample
            self.accept(None)
            self.video_hint = '저장했습니다. 다음 위치로 판을 옮기고 거리와 기울기를 바꾸세요.'
        else:
            self.video_hint = value
            self.hint.set(value)
            if action in ('switch1','switch2'):
                self.switch((1 if action=='switch1' else 2,))

    def persist(self, data):
        current = load_json(self.path) if self.path.exists() else {}
        if current != self.session:
            raise ValueError('다른 창에서 보정이 변경됐습니다. 이 창을 다시 여세요.')
        write_json(self.path, data)
        self.session = data

    def switch(self, slots):
        if self.take:
            self.stop_take()
        self.last_seq = None
        self.last_views.clear()
        super().switch(slots)

    def clear_pair(self):
        self.fixed.clear()
        self.points.clear()
        self.displayed.clear()
        self.result = None
        self.stage = 'board'
        self.shutter.configure(command=self.capture, state='disabled')
        if self.slots == (2,):
            self.labels[2].configure(text='2번 · 다음 1번 촬영 후 연결')
            self.panels[2].delete('all')
            self.switch((1,))

    def pair_ready(self):
        self.stage = 'align'
        self.secondary.configure(state='disabled')
        self.shutter.configure(text='다시 촬영', state='normal', command=self.cancel_pair)
        self.hint.set('왼쪽 노란 점과 같은 실제 교점을 오른쪽에서 한 번 클릭하세요.')
        for i in (1,2):
            self.paint(i,self.fixed[i],None)
            grid = plain_grid(self.points[i])
            for end in ENDS[:1] if i==1 else ENDS:
                self.mark(i,grid[end],'#ffcf37' if i==1 else '#18cee9')

    def cancel_pair(self):
        self.clear_pair()
        self.board_title()

    def mark(self,slot,point,color):
        x0,y0,sx,sy = self.viewport[slot]
        x,y = np.asarray(point)*[sx,sy]+[x0,y0]
        self.panels[slot].create_oval(x-7,y-7,x+7,y+7,outline=color,width=3)

    def click(self,slot,event):
        if slot not in self.viewport:
            return
        x,y,sx,sy = self.viewport[slot]
        p = np.array([(event.x-x)/sx,(event.y-y)/sy])
        if self.stage=='align' and slot==2:
            grid = plain_grid(self.points[2])
            choices = [e for e in ENDS if np.linalg.norm((p-grid[e])*[sx,sy])<=14]
            if len(choices)==1:
                self.accept(choices[0])
        elif self.stage=='select' and slot==1 and 1 in self.last_views:
            frame = self.last_views[1].data[0]
            if not (0<=p[0]<frame.shape[1] and 0<=p[1]<frame.shape[0]):
                return
            if not self.clicks:
                self.face_view = dict(self.last_views)
            self.clicks.append(p)
            self.mark(1,p,'#ffcf37')
            self.hint.set(f'100×100 mm 면 · 테두리를 따라 꼭짓점 {len(self.clicks)}/4 선택')
            if len(self.clicks)==4:
                self.stage = 'tracking'
                self.submit_motion(self.face_view, np.array(self.clicks))
                self.heading.set('4/4 선택 완료 · 두 영상에서 직육면체 맞추는 중')
                self.hint.set('두 화면에 상자가 보이게 잠시 고정하세요. 녹색 모서리가 뜨면 움직이세요.')
                self.clicks.clear()

    def accept(self, end):
        stills, sample = self.result
        try:
            frames, meta = pair_info(stills)
            meta['board'] = PLAIN_BOARD
            if self.session.get('meta',meta)!=meta:
                raise ValueError('저장된 장치 또는 해상도와 다릅니다.')
            if end is not None:
                sample['xy'][1] = align_plain_target(self.points[2],end)
            store_pair_images(self.directory,frames,sample)
            self.persist(dict(meta=meta,samples=self.session.get('samples',[])+[sample]))
        except (ValueError,OSError) as exc:
            if self.video:
                self.stop_video()
                self.board_title(str(exc))
            self.hint.set(str(exc))
            return
        self.clear_pair()
        if len(self.session['samples'])>=MIN_PAIRS:
            self.fit()
        else:
            self.board_title('판 위치와 기울기를 바꿔 주세요')

    def fit(self):
        self.stage = 'solve'
        self.resume_video = self.video is not None
        if self.video:
            self.stop_video()
        self.heading.set(f'{len(self.session["samples"])}쌍 · 카메라 보정 및 독립 검증 중')
        self.shutter.configure(state='disabled')
        self.work = self.pool.submit(solve_recorded,self.session['samples'],self.session['meta'],
                                     self.directory,self.finishing)

    def paused(self):
        if self.stage=='solve' and self.work.done():
            try:
                self.persist(dict(self.session,rig=self.work.result()))
                self.begin_motion()
            except (ValueError,cv2.error,OSError) as exc:
                self.clear_pair()
                self.board_title('검증 보류 · 다른 자세 추가')
                self.heading.set(self.heading.get()+'   '+str(exc))
                self.secondary.configure(text='새 보정')
                if self.resume_video:
                    self.start_video()
        return self.stage in ('align','solve','confirm_reset') or (
            self.stage=='select' and bool(self.clicks))

    def begin_motion(self):
        if self.video:
            self.stop_video()
        self.tracker = CuboidMotion(self.session['rig'],EdgePreview())
        self.turn_label.pack(after=self.heading_label)
        self.take_bar.pack(after=self.heading_label,pady=4)
        self.mode_button.pack(side='left',padx=6)
        self.update_mode_button()
        self.displayed.clear()
        self.job = None
        self.select_face()
        if self.slots!=(1,2) or self.next_slots:
            self.switch((1,2))

    def requires_both(self):
        return self.stage in ('select','tracking')

    def toggle_take(self):
        if self.take:
            self.stop_take()
            return
        if self.saving or self.exit_requested:
            return
        if (self.stage!='tracking' or time.perf_counter_ns()-self.last_pose_stamp>1_500_000_000
                or set(self.group.workers)!={1,2}):
            self.take_status.configure(text='양쪽에서 상자의 녹색 모서리가 확인되면 시작하세요.')
            return
        try:
            rec = self.group.start_recording(self.directory.parent/'motion_takes',self.fps,
                                             'BoxStudio · 실시간 두 영상과 자세')
            self.take = MotionTake(rec)
            write_json(rec.folder/'calibration.json',dict(meta=self.session['meta'],rig=self.session['rig']))
        except (OSError,RuntimeError,ValueError,cv2.error) as exc:
            if self.take:
                self.stop_take()
            messagebox.showerror('녹화 시작 실패',str(exc),parent=self.win)
            return
        for button in (self.shutter,self.secondary,self.mode_button,self.plot_button):
            button.configure(state='disabled')
        self.record_button.configure(text='녹화 중단 · 그래프 보기')
        self.update_take_time(rec)

    def update_take_time(self, rec):
        if not self.take or self.take.recording is not rec:
            return
        if rec.error:
            self.stop_take()
            return
        seconds = int((time.perf_counter_ns()-rec.start_ns)/1e9)
        self.take_status.configure(text=f'녹화 중  {seconds//60:02d}:{seconds%60:02d}')
        self.win.after(250,self.update_take_time,rec)

    def stop_take(self):
        take,self.take = self.take,None
        self.group.stop_recording()
        # The single worker completes any pending in-range pose before writing the chart.
        self.saving = self.pool.submit(take.finish)
        self.record_button.configure(text='저장 중',state='disabled')
        self.take_status.configure(text='영상과 전체 구간 그래프를 저장하고 있습니다.')
        self.win.after(80,self.finish_take)

    def finish_take(self):
        if not self.saving.done():
            self.win.after(80,self.finish_take)
            return
        try:
            folder,duration,count = self.saving.result()
            self.last_chart = folder/'motion_result.png'
            self.take_status.configure(text=f'{duration:.1f}초 저장 · 자세 {count}회')
            if not self.exit_requested:
                self.open_chart()
        except Exception as exc:
            self.last_chart = None
            self.take_status.configure(text=f'결과 저장 실패 · {exc}')
            messagebox.showerror('결과 저장 실패',str(exc),parent=self.win)
        finally:
            self.saving = None
            self.record_button.configure(text='이동 녹화 시작',state='normal')
            self.plot_button.configure(state='normal' if self.last_chart else 'disabled')
            for button in (self.shutter,self.secondary,self.mode_button):
                button.configure(state='normal')

    def open_chart(self):
        if not self.last_chart:
            return
        try:
            with Image.open(self.last_chart) as chart:
                chart.thumbnail((int(self.win.winfo_screenwidth()*.85),
                                 int(self.win.winfo_screenheight()*.76)),Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(chart,master=self.win)
        except OSError as exc:
            messagebox.showerror('그래프 열기 실패',str(exc),parent=self.win)
            return
        if self.chart_window and self.chart_window.winfo_exists():
            self.chart_window.destroy()
        window = self.chart_window = tk.Toplevel(self.win)
        window.title('이동 측정 결과 · '+self.last_chart.parent.name)
        window.transient(self.win)
        label = ttk.Label(window,image=photo)
        label.image = photo
        label.pack()
        ttk.Label(window,text=str(self.last_chart.parent)).pack()
        ttk.Button(window,text='닫기',command=window.destroy).pack(pady=4)
        window.lift()

    def update_mode_button(self):
        self.mode_button.configure(text='SAM2 + 두 영상 보기' if self.edge_experiment else '엣지만으로 3D 보기')

    def toggle_mode(self):
        if self.stage not in ('select','tracking'):
            return
        self.edge_experiment = not self.edge_experiment
        self.scene.gap()
        self.update_mode_button()
        if self.stage=='tracking':
            self.hint.set('다음 영상 쌍부터 적용합니다.')

    def waiting_views(self, views):
        for i,v in views.items():
            if i!=2 or not self.edge_experiment:
                self.paint(i,v,None)
                self.labels[i].configure(text=f'{i}번 · 실시간')
        if self.edge_experiment:
            self.scene.draw(self.panels[2],self.tracker)
            self.labels[2].configure(text='가상 3D · 측정 대기')

    def draw_box(self,slot,view,overlay):
        self.paint(slot,view,None)
        x,y,sx,sy = self.viewport[slot]
        segments,verified = overlay
        for line,matched in zip(segments,verified):
            coords = (line*[sx,sy]+[x,y]).ravel().tolist()
            self.panels[slot].create_line(*coords,fill='#48ff91' if matched else '#ffc461',
                                          width=2,dash=() if matched else (4,4))

    def select_face(self, note=''):
        if self.take:
            self.stop_take()
        self.last_pose_stamp = 0
        self.stage = 'select'
        self.scene = Wireframe()
        self.face_view = None
        self.clicks.clear()
        self.turn_message.set('네 점을 선택하면 회전 측정을 시작합니다.')
        self.heading.set('상자 이동 측정' + (f'   ·   {note}' if note else ''))
        self.hint.set('책상 요 측정 시 상자를 세우고 100×100 mm 앞면의 왼쪽 위 → 오른쪽 위 → 오른쪽 아래 → 왼쪽 아래를 클릭하세요.')
        self.shutter.configure(text='면 다시 지정',state='normal',command=self.select_face)
        self.secondary.configure(text='새 보정',state='normal')

    def secondary_action(self):
        if self.stage=='confirm_reset':
            try:
                if self.session:
                    write_json(self.directory/f'archive_{time.time_ns()}.json',self.session)
                self.persist({})
            except (OSError,ValueError) as exc:
                self.hint.set(str(exc))
                return
            self.tracker = self.motion_job = None
            self.turn_label.pack_forget()
            self.mode_button.pack_forget()
            self.take_bar.pack_forget()
            self.clear_pair()
            self.board_title()
            self.restart()
        elif self.stage in ('align','solve'):
            return
        elif self.secondary.cget('text')=='새 보정':
            self.previous_stage = self.stage
            self.stage = 'confirm_reset'
            self.hint.set('현재 세션을 보관하고 새로 시작할까요?')
            self.secondary.configure(text='보관하고 시작')
            self.shutter.configure(text='취소',state='normal',command=self.cancel_reset)
        else:
            self.restart()

    def cancel_reset(self):
        if self.previous_stage=='incompatible':
            self.stage = 'incompatible'
            self.secondary.configure(text='새 보정')
            self.shutter.configure(state='disabled')
        elif self.tracker:
            self.select_face()
        else:
            self.clear_pair()
            self.board_title()

    def submit_motion(self, views, initial=None):
        source = views[1]
        target = views.get(2)
        if target and abs(target.data[2]-source.data[2])>40_000_000:
            target = None
        self.last_seq = source.data[2]
        self.used_stamps = {i:v.data[2] for i,v in views.items()}
        if initial is not None:
            self.counter = TurnCounter()
            self.turn_message.set('회전 0°   ·   확인된 회전 0바퀴')
        if self.take and target:
            job = self.pool.submit(self.take.measure,self.tracker,views,initial,self.edge_experiment)
        else:
            job = self.pool.submit(self.tracker.measure,source.data[0],target.data[0] if target else None,
                                   initial,edges_only=self.edge_experiment)
        self.motion_job = views,job,self.edge_experiment

    def motion_preview(self, views):
        if self.stage=='incompatible':
            for i,v in views.items():
                self.paint(i,v,None)
                self.labels[i].configure(text=f'{i}번 · 실시간')
            # A USB fallback may temporarily have disabled the capture control.
            self.shutter.configure(state='normal')
            return True
        if self.stage=='board' and self.video:
            for i,view in views.items():
                frame,seq,stamp = view.data[:3]
                if stamp!=self.video_stamps.get(i):
                    self.video.push(i,seq,stamp,view.last_wall_ns,frame)
                    self.video_stamps[i] = stamp
        if self.stage not in ('select','tracking'):
            return False
        expected = self.session['rig']['size']
        if any(list(v.data[0].shape[1::-1])!=expected for v in views.values()):
            self.heading.set('측정 보류 · 보정 해상도와 다릅니다.')
            self.last_views.clear()
            return True
        if self.motion_job and self.motion_job[1].done():
            batch,job,edge_input = self.motion_job
            self.motion_job = None
            if self.stage=='tracking':
                try:
                    overlays,delta,angles = job.result()
                    if edge_input!=self.edge_experiment or 1 not in views or not self.fresh({1:batch[1]}):
                        self.heading.set('현재 프레임 대기 · 이동량 갱신 중')
                        self.waiting_views(views)
                    else:
                        if not self.last_pose_stamp and not self.take and not self.saving:
                            self.take_status.configure(text='추적 중 · 이동 녹화 시작을 누르세요.')
                        self.last_pose_stamp = batch[1].data[2]
                        self.counter.update(self.tracker.last.rotation,batch[1].data[2])
                        heading = table_heading(self.tracker.origin.rotation,self.tracker.last.rotation)
                        yaw_text = f'{heading:+.1f}°' if np.isfinite(heading) else '수평 투영 부족'
                        self.turn_message.set(f'책상 요 {yaw_text}   ·   '+self.counter.summary())
                        for i,overlay in enumerate(overlays,1):
                            if i==2 and self.edge_experiment:
                                self.scene.draw(self.panels[i],self.tracker,overlays)
                                self.labels[i].configure(text='가상 3D · 두 카메라의 선분으로 추정')
                                continue
                            self.draw_box(i,batch[i],overlay)
                            self.labels[i].configure(text=f'{i}번 · 모서리 {int(overlay[1].sum())}개 검증')
                        self.heading.set(f'카메라 1 기준   ·   ΔX {delta[0]:+.1f}    ΔY {delta[1]:+.1f}    ΔZ {delta[2]:+.1f} mm'
                                         f'     |     이동 {np.linalg.norm(delta):.1f} mm')
                        self.hint.set(f'처음 상자 축 기준   롤(X) {angles[0]:+.1f}°   피치(Y) {angles[1]:+.1f}°   요(Z) {angles[2]:+.1f}°'
                                      '     |     이동축 +X 오른쪽 · +Y 아래 · +Z 카메라 앞쪽')
                except TrackingGap as exc:
                    self.counter.interrupt()
                    self.turn_message.set(self.counter.summary(waiting=True))
                    self.heading.set('입체 자세 확인 중 · 측정 보류')
                    self.hint.set(str(exc)+' · 양쪽에 상자가 보이면 자동으로 다시 맞춥니다.')
                    self.waiting_views(views)
                except Exception as exc:
                    self.select_face('추적 보류')
                    self.hint.set(str(exc)+' · 1번에서 같은 면을 다시 선택하세요.')
        if self.stage=='select':
            self.last_views = dict(views)
            for i,v in views.items():
                self.paint(i,v,None)
                self.labels[i].configure(text=f'{i}번 · 실시간')
        elif 1 not in views:
            self.waiting_views(views)
            self.heading.set('측정 보류 · 1번 영상 대기')
            self.counter.interrupt()
            self.turn_message.set(self.counter.summary(waiting=True))
        elif not self.motion_job:
            pair = synchronized_views(self.group.workers,self.used_stamps,time.perf_counter_ns()) if 2 in views else {}
            if pair:
                self.submit_motion(pair)
            elif self.last_seq is not None and time.perf_counter_ns()-self.last_seq>650_000_000:
                self.counter.interrupt()
                self.heading.set('측정 보류 · 40 ms 이내의 새 영상 쌍을 기다립니다')
                self.turn_message.set(self.counter.summary(waiting=True))
                self.waiting_views(views)
        return True


def main():
    configure_display()
    root = tk.Tk()
    root.title('QuadPose · 보정과 상자 이동')
    status = ttk.Label(root,text='카메라를 찾는 중입니다.',padding=20)
    status.pack()
    def connect():
        devices = discover()
        session = load_json(DIRECTORY/'active.json') if (DIRECTORY/'active.json').exists() else {}
        paths = session.get('meta',{}).get('devices',[])
        indexed = {d['path']:d for d in devices}
        if len(paths)==2 and all(p in indexed for p in paths):
            selected = [indexed[p] for p in paths]
        else:
            selected = [d for d in devices if not any(s in d['name'].lower()
                       for s in ('ativ','integrated','built-in','virtual','obs'))][:2]
        if len(selected)<2:
            status.configure(text='외장 카메라 두 대를 연결하세요. 연결되면 자동으로 시작합니다.')
            root.after(1800,connect)
            return
        status.destroy()
        BoxStudio(root,dict(enumerate(selected,1)),DIRECTORY,session)
    root.after(60,connect)
    root.mainloop()


if __name__=='__main__':
    main()
