import React, { useCallback, useEffect, useRef, useState } from "react";
import { Camera, ChevronDown, Circle, ExternalLink, FolderOpen, Plug, RefreshCw, SlidersHorizontal, Square, Video } from "lucide-react";
import { API_BASE, cameraStreamUrl, rpc } from "../api";
import { axes, AxisLegend, AxisRange, colors, MotionChart } from "./MotionChart";
import { StereoControls, type StereoStatus } from "./StereoControls";
import { LivePoseScene } from "./PoseScene";

interface CameraDevice {
  key: string;
  index: number;
  name: string;
  backend: number;
}

interface SlotStatus {
  slot: number;
  connected: boolean;
  has_frame?: boolean;
  status: string;
  error: string;
  fps: number;
  size_px: [number, number] | null;
  stalled: boolean;
  written: number;
  dropped: number;
  device_name: string;
  device_key?: string;
}

interface CameraStatusPayload {
  connected: boolean;
  slots: SlotStatus[];
  stereo: StereoStatus | null;
  recording: {
    active: boolean;
    ready: boolean;
    elapsed_s: number;
    folder: string;
    folder_name: string;
    total_written: number;
    total_dropped: number;
    error: string;
    done: boolean;
    motion_status: string;
    has_motion: boolean;
  };
}

const slots = [1, 2, 3];
const none = "none";
const receiving = (slot?: SlotStatus) => Boolean(slot?.has_frame && !slot.stalled && !slot.error);
const message = (error: unknown) => error instanceof Error ? error.message : String(error);

// CAM 01 coordinates in mm. The calibrated table corners span X and Z;
// Y includes the space visible above the tabletop from the side cameras.
const measuredBench = {
  calibration: "1b496f95c5a444ad83849ca18d24dc09",
  min: [-394, -300, 539],
  max: [324, 162, 944],
};
const boxRadiusMm = 75; // Half the diagonal of the 100 × 100 × 50 mm box.
const angleAxis = { min: -180, max: 180 };
const benchSpanMm = Math.ceil((Math.max(...measuredBench.max.map((v,i) => v-measuredBench.min[i])) + boxRadiusMm) / 100)*100;
const benchSpanAxis = { min: -benchSpanMm, max: benchSpanMm };
const livePlots = [
  {quantity: "heading", title: "책상 위 회전", unit: "°"},
  {quantity: "rotation", title: "롤·피치·요", unit: "°"},
  {quantity: "delta", title: "시작점 대비 변위", unit: "mm"},
] as const;

function displacementAxis(stereo: StereoStatus): AxisRange | null {
  if (stereo.calibration_id !== measuredBench.calibration) return benchSpanAxis;
  if (!stereo.pose) return null;
  const { center_mm, delta_mm } = stereo.pose;
  const origin = center_mm.map((center, i) => Math.round(center - delta_mm[i]));
  const min = Math.min(0, ...measuredBench.min.map((v,i) => v-origin[i]-boxRadiusMm));
  const max = Math.max(0, ...measuredBench.max.map((v,i) => v-origin[i]+boxRadiusMm));
  return { min: Math.min(-100,100*Math.floor(min/100)), max: Math.max(100,100*Math.ceil(max/100)) };
}

function LivePlots({ stereo, segment }: { stereo: StereoStatus; segment: boolean }) {
  // The origin is invariant as the box moves. Retain its axis during tracking gaps.
  const bounds = displacementAxis(stereo);
  const [savedBounds, setSavedBounds] = useState(bounds);
  const min = bounds?.min, max = bounds?.max;
  useEffect(() => {
    if (min !== undefined && max !== undefined) setSavedBounds({min, max});
  }, [min, max]);
  const { history } = stereo;
  const start = history[0]?.t ?? 0, end = history.at(-1)?.t ?? start;
  return <div className="demo-plots">{livePlots.map(plot => {
    const quantity = plot.quantity === "rotation" && segment ? "segment" : plot.quantity;
    const title = quantity === "segment" ? "구간 회전벡터" : plot.title;
    const unit = plot.unit;
    const range = quantity === "delta" ? savedBounds : angleAxis;
    return <section className="demo-plot" key={quantity} aria-label={title}>
      <header><h3>{title} <small>{(quantity === "segment" || quantity === "rotation") && stereo.pose_frame_slot === 1 ? "CAM 01 고정축 · " : ""}{unit}</small></h3>{quantity !== "heading" && <AxisLegend quantity={quantity}/>}</header>
      {range ? <MotionChart rows={history} quantity={quantity} start={start} end={end} fixedAxis={range} showTime={quantity === "delta"}/>
        : <p>첫 위치 측정을 기다립니다.</p>}
    </section>;
  })}</div>;
}

function CameraPreview({ slot, info, revision }: { slot: number; info?: SlotStatus; revision: number }) {
  const live = receiving(info);
  return <figure className="demo-camera">
    {live ? <img alt={`카메라 ${slot} 실시간 영상`} src={cameraStreamUrl(slot, revision)}/>
      : <div className="demo-camera-wait"><Camera/><span>{info?.error || (info?.stalled ? "영상 수신 지연" : info?.connected ? "영상 수신 대기" : "카메라 연결 대기")}</span></div>}
    <figcaption><b>CAM 0{slot}</b>{live && <span>수신 {info!.fps.toFixed(1)} fps</span>}</figcaption>
  </figure>;
}

export function CameraStudioView({ defaultRecordingsDir, onAnalyze }: {
  defaultRecordingsDir: string; onAnalyze: (folder: string) => void;
}) {
  const [backend, setBackend] = useState("MSMF");
  const [resolution, setResolution] = useState("1280x720");
  const [fps, setFps] = useState("30");
  const [devices, setDevices] = useState<CameraDevice[]>([]);
  const [selection, setSelection] = useState<Record<number, string>>({});
  const [status, setStatus] = useState<CameraStatusPayload | null>(null);
  const [saveDir, setSaveDir] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [statusError, setStatusError] = useState("");
  const [revision, setRevision] = useState(0);
  const [settings, setSettings] = useState(false);
  const [monitor, setMonitor] = useState<"pose" | "overlay" | "raw" | null>(() =>
    new URLSearchParams(window.location.search).get("view") === "rig" ? "pose" : null);
  const [rotationView, setRotationView] = useState("segment");
  const lastSelection = useRef<Record<number, string> | null>(null);

  async function scan(target: string, previous: Record<number, string> | null = null) {
    setBusy(true); setError("");
    try {
      const found = await rpc<{ devices: CameraDevice[] }>("camera.scan", { backend: target });
      const external = found.devices.filter(d => !/ativ|integrated|built-in|virtual|obs/i.test(d.name));
      const preferred = external.length ? external : found.devices;
      setDevices(found.devices);
      setSelection(Object.fromEntries(slots.map(slot => {
        const old = previous?.[slot];
        if (old === none || found.devices.some(d => d.key === old)) return [slot, old];
        return [slot, !previous ? preferred[slot - 1]?.key ?? none : none];
      })));
    } catch (e) { setError(message(e)); }
    finally { setBusy(false); }
  }

  const poll = useCallback(async () => {
    try {
      const fresh = await rpc<CameraStatusPayload>("camera.status");
      if (fresh.connected) lastSelection.current = Object.fromEntries(fresh.slots.map(s => [s.slot, s.device_key || none]));
      setStatus(fresh); setStatusError("");
    } catch {
      setStatus(null); setStatusError("Studio 연결을 확인하고 있습니다.");
    }
  }, []);
  useEffect(() => {
    void poll();
    const timer = window.setInterval(() => void poll(), 600);
    return () => clearInterval(timer);
  }, [poll]);
  useEffect(() => {
    if (status?.connected === false) void scan(backend, lastSelection.current);
  }, [status?.connected]);

  const connected = Boolean(status?.connected);
  const rec = status?.recording;
  const recording = Boolean(rec?.active);
  const stereo = status?.stereo;
  const readings = stereo?.readings === undefined ? stereo?.pose : stereo.readings;
  const hasSegment = stereo?.segment_readout === true;
  const showSegment = hasSegment && rotationView === "segment";
  const tracking = stereo?.phase === "tracking";
  const views = slots.map(n => status?.slots.find(s => s.slot === n));
  const ready = views.every(receiving);
  const sources = status?.slots.filter(s => s.connected) ?? [];
  const inputCount = views.filter(receiving).length;
  const directory = saveDir ?? defaultRecordingsDir;

  async function act(method: string, params: Record<string, unknown> = {}) {
    setBusy(true); setError("");
    try {
      await rpc(method, params);
      if (method === "camera.connect") setRevision(n => n + 1);
      await poll();
    } catch (e) { setError(message(e)); }
    finally { setBusy(false); }
  }
  function record() {
    void act(recording ? "camera.record_stop" : "camera.record_start", recording ? {} :
      { directory, fps: Number(fps), note });
  }
  const recordButton = <button className={recording ? "demo-stop" : "demo-primary"} onClick={record}
    disabled={busy || (!recording && !rec?.ready)}>{recording ? <Square/> : <Circle/>}
    {recording ? "녹화 종료" : "영상·좌표 녹화"}</button>;
  const selectedCount = Object.values(selection).filter(v => v !== none).length;
  const canShowScene = tracking || (stereo?.phase === "ready" && !!stereo.calibration_id);
  const activeMonitor = monitor ?? (tracking ? "pose" : "raw");
  const showScene = canShowScene && activeMonitor === "pose";
  const showOverlay = tracking && activeMonitor === "overlay";
  const showTrackingStream = showOverlay && (stereo?.continuous_preview || stereo?.pose);
  const stage = tracking ? 2 : stereo?.phase === "selecting" ? 1 : 0;

  return <main className={`motion-workspace demo-workspace${tracking ? " is-tracking" : ""}`}><div className="motion-content">
    <header className="demo-heading"><h1>상자 움직임 추적</h1>
      <span className={"measure-state " + (recording ? "recording" : inputCount ? "valid" : "")}>
        {recording ? `녹화 중 · ${rec!.elapsed_s.toFixed(0)}초` : `카메라 ${inputCount} / 3대 수신`}</span></header>
    {(error || statusError || rec?.error) && <p role="alert" className="studio-error-banner">{error || statusError || rec?.error}</p>}
    <section className="demo-stage" aria-label="실시간 영상과 추적 제어">
      <ol className="demo-progress" aria-label="시연 진행 단계">{["영상 확인","물체 인식","자세 추적"].map((label,i) =>
        <li key={label} aria-current={i === stage ? "step" : undefined}>{label}</li>)}</ol>
      {canShowScene && <div className="demo-monitor-bar">
        <div className="motion-switch" aria-label="실시간 영상 선택">
          <button aria-pressed={showScene} onClick={() => setMonitor("pose")}>3D 자세</button>
          {tracking && <button aria-pressed={showOverlay} onClick={() => setMonitor("overlay")}>추적 영상</button>}
          <button aria-pressed={!showScene && !showOverlay} onClick={() => setMonitor("raw")}>원본 영상</button></div>
        {tracking && <a href={API_BASE + "/api/stereo/stream"} target="_blank" rel="noreferrer">송출 열기 <ExternalLink/></a>}</div>}
      {showScene ? <LivePoseScene key={stereo?.calibration_id} tracking={tracking}/>
        : showTrackingStream ? <div className="demo-overlay"><img src={API_BASE + "/api/stereo/stream"} alt="세 카메라 영상과 측정한 상자 모서리"/>
        <span>{stereo?.pose ? (stereo.pose.source === "assist" ? "보조 융합 CAM " : "측정 CAM ") + (stereo.pose.used_slots ?? stereo.slots).map(s => String(s).padStart(2,"0")).join(" · ") : "측정 보류 · 실시간 원본"}</span></div>
        : <div className="demo-views">{views.map((info, i) => <CameraPreview key={i} slot={i+1} info={info} revision={revision}/>)}</div>}
      {stereo ? <StereoControls stereo={stereo} ready={ready || Boolean(stereo.calibration_id && inputCount >= 2)} recording={recording} refresh={poll}
        recordButton={recordButton}/>
        : <div className="demo-actionbar"><div><h2>{connected ? "카메라 입력 확인" : "카메라 연결"}</h2>
          <p>{connected ? "CAM 01·02·03의 영상을 확인하세요." :
            busy ? "카메라를 찾고 있습니다." : selectedCount ? "세 카메라에 상자가 함께 보이도록 배치하세요." : "설정에서 사용할 카메라 세 대를 선택하세요."}</p></div>
          {recording ? recordButton : connected || !selectedCount
            ? <button onClick={() => setSettings(true)}>카메라 설정</button>
            : <button className="demo-primary" disabled={busy || !status}
              onClick={() => void act("camera.connect", { slots: selection, resolution, fps: Number(fps) })}><Plug/>카메라 연결</button>}
        </div>}
    </section>
    {rec?.motion_status && !recording && <div className="demo-saved"><span role="status">{rec.motion_status}</span>
      {rec.has_motion && <button className="demo-primary" onClick={() => onAnalyze(rec.folder_name)}>이 촬영의 결과 보기</button>}</div>}
    {tracking && <section className="demo-metrics" aria-label="실시간 위치 측정">
      <div className="demo-position"><h2>상자 중심 위치 <small>CAM 01 광학 중심 · mm{readings?.held_position && " · 직전값"}</small></h2>
        <div className="demo-axis-row">{axes.map((axis,i) => <div key={axis}>
          <b style={{color: colors[i]}}>{axis}</b><strong>{readings?.center_mm[i]?.toFixed(1) ?? "—"}</strong></div>)}</div>
        <small>+X 오른쪽 · +Y 아래 · +Z 카메라 앞쪽</small>
        <h2>상자 회전 <small>{stereo.pose_frame_slot === 1 ? "CAM 01" : "기준 자세 대비"} · °{readings?.held_rotation && " · 직전값"}</small></h2>
        {hasSegment && <select aria-label="회전 표시 방식" value={rotationView} onChange={e => setRotationView(e.target.value)}>
          <option value="segment">구간 회전벡터</option><option value="euler">영점 대비 롤·피치·요</option>
        </select>}
        <div className="demo-axis-row">{(showSegment ? axes : ["롤","피치","요"]).map((a,i) => <div key={a}><b style={{color:colors[i]}}>{a}</b>
          <strong>{(showSegment ? readings?.segment_deg : readings?.rotation_deg)?.[i]?.toFixed(1) ?? "—"}</strong></div>)}</div>
        {showSegment && <button disabled={busy || !stereo.pose?.segment_deg || !readings?.segment_deg} onClick={() => void act("stereo.segment_reference")}>현재 자세에서 구간 시작</button>}
      </div><LivePlots key={stereo.calibration_id} stereo={stereo} segment={showSegment}/></section>}

    <section className="demo-settings">
      <button className="demo-disclosure" aria-expanded={settings} aria-controls="capture-settings"
        onClick={() => setSettings(v => !v)}><SlidersHorizontal/>카메라 및 녹화 설정<ChevronDown/></button>
      {settings && <div id="capture-settings" className="demo-settings-body">
        <fieldset><legend>입력 장치</legend>
          <div className="demo-fields">{slots.map(slot => {
            const active = status?.slots.find(s => s.slot === slot);
            const current = connected ? active?.device_key || none : selection[slot] || none;
            return <label key={slot}>CAM 0{slot}
              <select disabled={connected || busy} value={current}
                onChange={e => setSelection(prev => ({...prev, [slot]: e.target.value}))}>
                <option value={none}>사용 안 함</option>
                {current !== none && !devices.some(d => d.key === current) && <option value={current}>{current}</option>}
                {devices.map(d => <option key={d.key} value={d.key}>{d.key}</option>)}</select></label>;
          })}</div>
          {!connected && <div className="demo-fields">
            <label>백엔드<select value={backend} disabled={busy} onChange={e => {setBackend(e.target.value); void scan(e.target.value);}}>
              <option>DirectShow</option><option>MSMF</option></select></label>
            <label>해상도<select value={resolution} onChange={e => setResolution(e.target.value)}>
              {["640x480","1280x720","1920x1080"].map(v => <option key={v}>{v}</option>)}</select></label>
            <label>요청 FPS<select value={fps} onChange={e => setFps(e.target.value)}><option>15</option><option>30</option></select></label></div>}
          <div className="demo-setting-actions">{connected
            ? <button disabled={busy || recording} onClick={() => void act("camera.disconnect")}>카메라 연결 해제</button>
            : <><button disabled={busy} onClick={() => void scan(backend, selection)}><RefreshCw/>장치 다시 찾기</button>
              <button disabled={busy || !selectedCount || !status} onClick={() => void act("camera.connect", {slots:selection,resolution,fps:Number(fps)})}>선택한 카메라 연결</button></>}
            {connected && <small>{sources.map(s => `CAM 0${s.slot} · ${s.size_px?.join("×") || s.status}`).join(" / ")}</small>}</div>
        </fieldset>
        <fieldset><legend>녹화</legend><div className="demo-fields">
          <label>저장 폴더<input value={directory} onChange={e => setSaveDir(e.target.value)} disabled={recording}/></label>
          <label>촬영 메모<input value={note} onChange={e => setNote(e.target.value)} disabled={recording}/></label></div>
          <div className="demo-setting-actions"><button disabled={!directory && !rec?.folder}
            onClick={() => void act("system.open_folder", {path: rec?.folder || directory})}><FolderOpen/>저장 폴더 열기</button>
            {!tracking && !recording && <button disabled={busy || !rec?.ready} onClick={record}><Video/>원본만 녹화</button>}
            {rec?.done && !rec.motion_status && <small>저장 완료 · {rec.folder_name}</small>}
            {recording && <small>저장 {rec!.total_written} · 누락 {rec!.total_dropped} 프레임</small>}</div></fieldset>
        {stereo && !recording && ["needs_calibration","ready"].includes(stereo.phase) &&
          <button disabled={!ready || busy} onClick={() => void act("stereo.calibrate")}>{stereo.calibration_id ? "체커보드 다시 보정" : "세 카메라 보정 시작"}</button>}
        {tracking && <small>롤·피치·요 {readings?.rotation_deg?.map(v => v.toFixed(1)).join(" / ") ?? "—"}° ·
          책상 요 {readings?.table_yaw_deg?.toFixed(1) ?? "—"}°{readings?.held_rotation && " (직전값)"} · {readings?.turns ?? "—"}바퀴 ·
          프레임 시차 {readings?.skew_ms.toFixed(1) ?? "—"} ms{readings?.held_position && " (직전값)"}</small>}
        {tracking && stereo.assist_supported && <small>기본 회전 {stereo.primary_count}회 · 보조 {stereo.assist_enabled
          ? `채택 ${stereo.assist_count}회 / 후보 ${stereo.assist_status?.candidates ?? 0}회 · 축·중심 일치 ${stereo.assist_status?.agreements ?? 0}회`
          : "꺼짐"}{stereo.assist_status?.error && ` · 보조 처리 오류: ${stereo.assist_status.error}`}</small>}
      </div>}
    </section>
  </div></main>;
}
