"""Create a portable MP4 from a take's camera streams and measured pose timeline."""
import argparse
import csv
import math
import os
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from rig.common import load_json
from rig.rotation_angles import RotationReadout


ROOT = Path(__file__).resolve().parents[1]
WIDTH, CAMERA_HEIGHT, HEADER, PLOT_HEIGHT = 1280,360,62,470
FPS = 24


class Stream:
    def __init__(self, folder, slot, stack, width=WIDTH//2):
        self.cap = cv2.VideoCapture(str(folder/f'camera_{slot}.avi'))
        stack.callback(self.cap.release)
        with (folder/f'camera_{slot}_timestamps.csv').open(encoding='utf8',newline='') as src:
            self.times = np.array([float(row['seconds_from_record_start']) for row in csv.DictReader(src)])
        if len(self.times) and not self.cap.isOpened():
            raise ValueError(f'{slot}번 영상을 열 수 없습니다.')
        self.index = -1
        self.frame = np.zeros((CAMERA_HEIGHT,width,3),dtype=np.uint8)

    def read(self, index):
        if index<0 or index>=len(self.times):
            return np.zeros_like(self.frame)
        if self.index!=index:
            if index!=self.index+1:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
            ok,raw = self.cap.read()
            if not ok:
                raise ValueError(f'원본 영상에서 프레임 {index}을 읽지 못했습니다.')
            h,w = raw.shape[:2]
            width = self.frame.shape[1]
            scale = min(width/w,CAMERA_HEIGHT/h)
            size = (max(1,round(w*scale)),max(1,round(h*scale)))
            small = cv2.cvtColor(cv2.resize(raw,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            x,y = (width-size[0])//2,(CAMERA_HEIGHT-size[1])//2
            self.frame.fill(0)
            self.frame[y:y+size[1],x:x+size[0]] = small
            self.index = index
        return self.frame


class Plots:
    def __init__(self, data, duration):
        self.time = data['time_s']
        xyz = np.column_stack([data['delta_'+k+'_mm'] for k in 'xyz'])
        rpy = np.column_stack([data[k+'_deg'] for k in ('roll','pitch','yaw')])
        rpy = RotationReadout().series(rpy)
        rotation_label = 'CAM 01 고정축 회전 (°)' if 'rotation_frame_slot' in data.dtype.names else '처음 상자 축 기준 회전 (°)'
        groups = [('상자 중심 변위 (mm)',xyz,['X','Y','Z']),
                  ('원점에서의 거리 (mm)',np.linalg.norm(xyz,axis=1)[:,None],['거리']),
                  (rotation_label,rpy,['롤','피치','요'])]
        if 'table_yaw_deg' in data.dtype.names:
            groups.append(('책상 위 회전 (°)',data['table_yaw_deg'][:,None],['책상 요']))
        fig = Figure(figsize=(WIDTH/100,PLOT_HEIGHT/100),dpi=100)
        self.canvas = FigureCanvasAgg(fig)
        axes = fig.subplots(2,2).ravel()
        fig.subplots_adjust(left=.065,right=.98,bottom=.105,top=.92,wspace=.20,hspace=.52)
        self.artists = []
        self.cursors = []
        for ax,(title,values,labels) in zip(axes,groups):
            ax.set_xlim(0,duration)
            valid = values[np.isfinite(values)]
            lo,hi = (min(valid.min(),0),max(valid.max(),0)) if valid.size else (0,1)
            pad = max((hi-lo)*.12,.5)
            ax.set_ylim(lo-pad,hi+pad)
            ax.set_title(title,loc='left',fontsize=12,fontweight='bold',color='#23384b')
            ax.grid(alpha=.2)
            for label,y,color in zip(labels,values.T,('#186298','#bc5626','#298161')):
                # Wrapped heading is drawn as samples to avoid a false line across +/-180.
                style = '.' if label=='책상 요' else '.-'
                line, = ax.plot([],[],style,color=color,lw=1.5,ms=3,label=label,animated=True)
                self.artists.append((line,y))
            ax.legend(loc='upper right',ncol=len(labels),fontsize=8)
            self.cursors.append(ax.axvline(0,color='#455669',alpha=.55,lw=.8,animated=True))
        for ax in axes[len(groups):]:
            ax.set_visible(False)
        for ax in axes[2:len(groups)]:
            ax.set_xlabel('녹화 시간 (초)')
        self.canvas.draw()
        self.bg = self.canvas.copy_from_bbox(fig.bbox)

    def draw(self,t):
        self.canvas.restore_region(self.bg)
        end = self.time.searchsorted(t,side='right')
        for line,y in self.artists:
            line.set_data(self.time[:end],y[:end])
            line.axes.draw_artist(line)
        for cursor in self.cursors:
            cursor.set_xdata([t,t])
            cursor.axes.draw_artist(cursor)
        return np.asarray(self.canvas.buffer_rgba())[:,:,:3]


def export(source):
    from imageio_ffmpeg import get_ffmpeg_exe
    folder = source if source.is_dir() else source.parent
    take = folder if (folder/'session.json').is_file() else folder.parent
    table = folder/'motion_pose.csv'
    data = np.atleast_1d(np.genfromtxt(table,delimiter=',',names=True))
    if not len(data):
        raise ValueError('자세 CSV에 촬영 시간이 없습니다.')
    session = load_json(take/'session.json')
    if session['status']!='completed':
        raise ValueError('녹화가 끝나고 저장이 완료된 촬영을 선택하세요.')
    duration = (session['stop_monotonic_ns']-session['start_monotonic_ns'])/1e9
    result = folder/'motion_replay.mp4'
    slots = (1,2,3) if 'camera3_frame' in data.dtype.names else (1,2)
    inputs = [Path(__file__),table,take/'session.json',
              *(take/f'camera_{s}{suffix}' for s in slots for suffix in ('.avi','_timestamps.csv'))]
    if result.is_file() and result.stat().st_mtime>=max(p.stat().st_mtime for p in inputs):
        return result
    with ExitStack() as stack, rc_context({'font.family':'Malgun Gothic','axes.unicode_minus':False}):
        cuts = np.linspace(0, WIDTH, len(slots)+1, dtype=int)
        streams = [Stream(take,i,stack,cuts[i]-cuts[i-1]) for i in slots]
        plots = Plots(data,duration)
        font = ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts/malgun.ttf'),20)
        header = Image.new('RGB',(WIDTH,HEADER),'#152836')
        canvas = np.empty((HEADER+CAMERA_HEIGHT+PLOT_HEIGHT,WIDTH,3),np.uint8)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=folder)))/'replay.mp4'
        command = [get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
                   '-s',f'{WIDTH}x{len(canvas)}','-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264',
                   '-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
        proc = subprocess.Popen(command,stdin=subprocess.PIPE)
        try:
            # Ceiling preserves the tail of the take to within one output frame.
            count = math.ceil(duration*FPS)
            for n in range(count):
                t = duration if n==count-1 else n/FPS
                row = int(data['time_s'].searchsorted(t,side='right'))-1
                fresh = row >= 0 and t-data['time_s'][row] <= .35
                measured = fresh and np.isfinite(data['delta_x_mm'][row])
                state = '자세 측정' if measured and fresh else '측정 대기'
                if measured and 'used_camera_mask' in data.dtype.names:
                    mask = int(data['used_camera_mask'][row])
                    state += ' CAM ' + '·'.join(f'{s:02}' for s in slots if mask & (1 << (s-1)))
                top = header.copy()
                draw = ImageDraw.Draw(top)
                for slot, stream in zip(slots, streams):
                    idx = int(stream.times.searchsorted(t, side='right')) - 1
                    if idx >= 0 and t - stream.times[idx] > .35:
                        idx = -1
                    canvas[HEADER:HEADER+CAMERA_HEIGHT,cuts[slot-1]:cuts[slot]] = stream.read(idx)
                    draw.text((int(cuts[slot-1])+18,16),f'카메라 {slot}',font=font,fill='white')
                draw.text((WIDTH-18,16),f'{state}     {t:05.2f} / {duration:.2f} 초',anchor='ra',font=font,
                          fill='#b9eed4' if measured and fresh else '#ffceb2')
                canvas[:HEADER] = top
                canvas[HEADER+CAMERA_HEIGHT:] = plots.draw(t)
                proc.stdin.write(memoryview(canvas))
                if n%(FPS*5)==0:
                    print(f'{100*n/count:.0f}%',flush=True)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('MP4 인코딩에 실패했습니다.')
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdin.close()
        tmp.replace(result)
    return result


def main():
    from tkinter import filedialog, messagebox, Tk
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',nargs='?',type=Path)
    parser.add_argument('--open',action='store_true')
    args = parser.parse_args()
    root = Tk()
    root.withdraw()
    try:
        source = args.source
        if source is None:
            choice = filedialog.askopenfilename(parent=root,title='재생할 촬영의 측정 CSV 또는 기존 MP4 선택',
                initialdir=ROOT/'outputs/motion_takes',filetypes=[('측정 결과 또는 재생 영상','motion_pose.csv motion_replay.mp4')])
            if not choice:
                return
            source = Path(choice)
        result = source if source.is_file() and source.name=='motion_replay.mp4' else export(source)
        if args.open:
            os.startfile(result)
        print(result)
    except (OSError,ValueError,RuntimeError,ImportError,KeyError) as exc:
        if args.open:
            messagebox.showerror('재생 영상 열기 실패',str(exc),parent=root)
        raise
    finally:
        root.destroy()


if __name__=='__main__':
    main()
