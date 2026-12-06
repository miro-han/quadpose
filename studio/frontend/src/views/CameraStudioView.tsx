import React, { useCallback, useEffect, useRef, useState } from "react";
import { Box, Camera, ChevronDown, Circle, ExternalLink, FolderOpen, Plug, RefreshCw, SlidersHorizontal, Square, Video } from "lucide-react";
import { API_BASE, cameraStreamUrl, rpc } from "../api";
import { CompactSelector, MaterialSurface, StatusPill, UtilityAction, UtilityInput, UtilitySelect } from "../ui";
import { axes, AxisLegend, AxisRange, colors, displacementPlot, frdVector, MotionChart, RotationModeSelect,
  RotationReading, rotationPlots, segmentQuaternion, type RotationMode } from "./MotionChart";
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
const quaternionAxis = { min: -1, max: 1 };
const benchSpanMm = Math.ceil((Math.max(...measuredBench.max.map((v,i) => v-measuredBench.min[i])) + boxRadiusMm) / 100)*100;
const benchSpanAxis = { min: -benchSpanMm, max: benchSpanMm };

function displacementAxis(stereo: StereoStatus): AxisRange | null {
  if (stereo.calibration_id !== measuredBench.calibration) return benchSpanAxis;
  if (!stereo.pose) return null;
  const origin = stereo.plot_origin_mm;
  if (!origin) return benchSpanAxis;
  const min = Math.min(0, ...measuredBench.min.map((v,i) => v-origin[i]-boxRadiusMm));
  const max = Math.max(0, ...measuredBench.max.map((v,i) => v-origin[i]+boxRadiusMm));
  return { min: Math.min(-100,100*Math.floor(min/100)), max: Math.max(100,100*Math.ceil(max/100)) };
}

function LivePlots({ stereo, rotationMode }: { stereo: StereoStatus; rotationMode: RotationMode }) {
  // The origin is invariant as the box moves. Retain its axis during tracking gaps.
  const bounds = displacementAxis(stereo);
  const [savedBounds, setSavedBounds] = useState(bounds);
  const min = bounds?.min, max = bounds?.max;
  useEffect(() => {
    if (min !== undefined && max !== undefined) setSavedBounds({min, max});
  }, [min, max]);
  const { history } = stereo;
  const start = history[0]?.t ?? 0, end = history.at(-1)?.t ?? start;
  const quantities = ["take_delta", rotationMode] as const;
  return <div className="demo-plots">{quantities.map(quantity => {
    const isPosition = quantity === "take_delta";
    const {title, unit} = isPosition ? displacementPlot : rotationPlots[quantity];
    const range = isPosition ? savedBounds : quantity === "quaternion" ? quaternionAxis : undefined;
    return <section className="demo-plot" key={quantity} aria-label={title}>
      <header><h3>{title} · CAM 01 FRD <small>{unit}</small></h3><AxisLegend quantity={quantity}/></header>
      {isPosition && !range ? <p>첫 위치 측정을 기다립니다.</p> :
        <MotionChart rows={history} quantity={quantity} start={start} end={end} fixedAxis={range ?? undefined} showTime={!isPosition}/>}
    </section>;
  })}</div>;
}

function LivePreview({ src, alt, paused }: { src: string; alt: string; paused: boolean }) {
  const ref = useRef<HTMLImageElement>(null);
  useEffect(() => {
    const image = ref.current!;
    let onScreen = false;
    const update = () => {
      if (!onScreen || document.hidden || paused) image.removeAttribute("src");
      else if (image.getAttribute("src") !== src) image.setAttribute("src", src);
    };
    const observer = new IntersectionObserver(([entry]) => {
      onScreen = entry.isIntersecting;
      update();
    });
    observer.observe(image);
    document.addEventListener("visibilitychange", update);
    return () => {
      observer.disconnect();
      document.removeEventListener("visibilitychange", update);
      image.removeAttribute("src");
    };
  }, [src, paused]);
  return <img ref={ref} alt={alt}/>;
}

function CameraPreview({ slot, info, revision, recording, paused, selector }: {
  slot: number; info?: SlotStatus; revision: number; recording: boolean; paused: boolean; selector?: React.ReactNode;
}) {
  const live = receiving(info);
  return <MaterialSurface as="section" opticalEffects={false} className="camera-card" aria-label={`CAM 0${slot} 원본`}>
    <header className="camera-card-head"><div className="camera-card-title-group"><strong><Camera size={14}/> CAM 0{slot}</strong>{selector}</div>
      <StatusPill label={live ? `수신 ${info!.fps.toFixed(1)} fps` : info?.error ? "오류" : info?.stalled ? "수신 지연" : "대기"}
        tone={live ? "success" : info?.error ? "danger" : info?.stalled ? "warning" : "neutral"}/></header>
    <div className="camera-viewport">{live
      ? <LivePreview alt={`카메라 ${slot} 실시간 영상`} src={cameraStreamUrl(slot, revision)} paused={paused}/>
      : <span className="camera-placeholder">{info?.error || (info?.stalled ? "영상 수신 지연" : info?.connected ? "영상 수신 대기" : "카메라 연결 대기")}</span>}
    </div>
    {info?.connected && <div className="camera-meta-row"><span>{info?.size_px?.join(" × ")}</span>
      <span title={info?.device_name}>{recording ? `저장 ${info?.written ?? 0} · 누락 ${info?.dropped ?? 0}` : info?.device_name}</span></div>}
  </MaterialSurface>;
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
  const [pausePreviews, setPausePreviews] = useState(false);
  const statusRequest = useRef<Promise<void> | null>(null);
  const [revision, setRevision] = useState(0);
  const [settings, setSettings] = useState(false);
  const [monitor, setMonitor] = useState<"split" | "pose" | "overlay">(() =>
    new URLSearchParams(window.location.search).get("view") === "rig" ? "pose" : "split");
  const [fourthCamera, setFourthCamera] = useState(false);
  const [graphsOpen, setGraphsOpen] = useState(false);
  const [rotationMode, setRotationMode] = useState<RotationMode>("accumulated");
  const [modelChoice, setModelChoice] = useState("cad");
  const lastSelection = useRef<Record<number, string> | null>(null);

  async function scan(target: string, previous: Record<number, string> | null = null) {
    setBusy(true); setError("");
    try {
      const found = await rpc<{ devices: CameraDevice[] }>("camera.scan", { backend: target });
      const external = found.devices.filter(d => !/ativ|integrated|built-in|virtual|obs/i.test(d.name));
      const preferred = external.length ? external : found.devices;
      setDevices(found.devices);
      setSelection(Object.fromEntries([...slots, 4].map(slot => {
        const old = previous?.[slot];
        if (old === none || found.devices.some(d => d.key === old)) return [slot, old];
        return [slot, !previous && slot !== 4 ? preferred[slot - 1]?.key ?? none : none];
      })));
    } catch (e) { setError(message(e)); }
    finally { setBusy(false); }
  }

  const poll = useCallback(() => {
    if (statusRequest.current) return statusRequest.current;
    // MJPEG connections share the browser's per-origin connection pool with RPCs.
    const yieldStreams = window.setTimeout(() => setPausePreviews(true), 1500);
    statusRequest.current = rpc<CameraStatusPayload>("camera.status", {}, AbortSignal.timeout(5000)).then(fresh => {
      if (fresh.connected) lastSelection.current = Object.fromEntries(fresh.slots.map(s => [s.slot, s.device_key || none]));
      setStatus(fresh); setStatusError("");
      setPausePreviews(false);
    }).catch(() => {
      setStatus(null); setStatusError("Studio 연결을 확인하고 있습니다.");
    }).finally(() => {
      window.clearTimeout(yieldStreams);
      statusRequest.current = null;
    });
    return statusRequest.current;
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
  const centerFrd = frdVector(readings?.center_mm);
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
  const recordButton = <UtilityAction variant={recording ? "danger" : "solid"} onClick={record}
    icon={recording ? <Square size={14}/> : <Circle size={14}/>} disabled={busy || (!recording && !rec?.ready)}>
    {recording ? "녹화 종료" : tracking ? "영상·좌표 녹화" : "원본만 녹화"}</UtilityAction>;
  const selectedCount = Object.values(selection).filter(v => v !== none).length;
  const canShowScene = tracking || (stereo?.phase === "ready" && !!stereo.calibration_id);
  const mode = monitor === "pose" && canShowScene ? "pose" : monitor === "overlay" && tracking ? "overlay" : "split";
  const fourth = status?.slots.find(s => s.slot === 4);
  const showFourth = mode === "split" && fourth?.connected && (fourthCamera || !canShowScene);
  const legacyRaw = mode === "overlay" && !stereo?.continuous_preview && !stereo?.pose;
  const deviceOptions = [{value:none, label:"사용 안 함"}, ...devices.map(d => ({value:d.key, label:d.key}))];
  const connect = () => void act("camera.connect", {slots:selection, resolution, fps:Number(fps)});

  return <div className="studio-main capture-workbench">
    {(error || statusError || rec?.error) && <div role="alert" className="studio-error-banner">{error || statusError || rec?.error}</div>}
    <div className="studio-split">
      <div className={`camera-grid monitor-grid${mode !== "split" && !legacyRaw ? " monitor-expanded" : ""}`} aria-label="실시간 모니터">
        {(mode === "split" || legacyRaw) && slots.map((slot,i) => <CameraPreview key={slot} slot={slot} info={views[i]}
          revision={revision} recording={recording} paused={pausePreviews} selector={!connected ? <CompactSelector className="camera-inline-selector" ariaLabel={`CAM 0${slot} 장치`}
            value={selection[slot] ?? none} options={deviceOptions} disabled={busy}
            onChange={value => setSelection(previous => ({...previous,[slot]:value}))}/> : undefined}/>)}
        {showFourth && <CameraPreview slot={4} info={fourth} revision={revision} recording={recording} paused={pausePreviews}/>}
        {mode !== "overlay" && !showFourth && <MaterialSurface key="pose" as="section" opticalEffects={false} className="camera-card live-scene-card" aria-label="3D 자세 모니터">
          <header className="camera-card-head"><strong><Box size={14}/> 3D 자세</strong>
            <span className="studio-label">CAM 01 기준</span></header>
          {canShowScene ? <LivePoseScene key={stereo.calibration_id} tracking={tracking} previewModel={stereo.vision_available ? modelChoice : "cuboid"}/>
            : <div className="camera-viewport"><span className="camera-placeholder">
              {connected ? "보정이 완료되면 카메라 배치를 표시합니다." : "카메라 연결 및 보정 대기"}</span></div>}
        </MaterialSurface>}
        {mode === "overlay" && !legacyRaw && <MaterialSurface as="section" opticalEffects={false} className="camera-card" aria-label="추적 영상">
          <header className="camera-card-head"><strong><Video size={14}/> 추적 영상</strong></header>
          <div className="camera-viewport"><LivePreview src={API_BASE + "/api/stereo/stream"} alt="세 카메라 영상과 측정에 사용한 윤곽" paused={pausePreviews}/></div>
          <div className="camera-meta-row">{stereo.pose ? (stereo.pose.source === "assist" ? "보조 융합 CAM " : "측정 CAM ")
            + (stereo.pose.used_slots ?? stereo.slots).map(s => String(s).padStart(2,"0")).join(" · ") : "측정 보류 · 실시간 원본"}</div>
        </MaterialSurface>}
      </div>

      <MaterialSurface as="aside" opticalEffects={false} className="studio-sidebar capture-rail" aria-label="실시간 추적 및 녹화 제어">
        <header className="rail-heading"><h1>추적 · 녹화</h1><StatusPill
          label={recording ? `녹화 중 · ${rec!.elapsed_s.toFixed(0)}초` : status ? `수신 ${inputCount} / 3` : "상태 확인 중"}
          tone={recording ? "danger" : inputCount ? "success" : "neutral"}/></header>
        {stereo ? <StereoControls stereo={stereo} ready={ready || Boolean(stereo.calibration_id && inputCount >= 2)} recording={recording}
          modelChoice={modelChoice} setModelChoice={setModelChoice}
          refresh={poll} recordButton={recordButton}/>
          : <section className="sidebar-section"><p>{!status ? "서버에서 카메라 상태를 확인하고 있습니다." : connected ? "연결된 카메라의 원본을 녹화할 수 있습니다." :
            busy ? "카메라를 찾고 있습니다." : "카메라 장치를 선택하고 연결하세요."}</p>
            {connected || recording ? recordButton : <UtilityAction variant="solid" icon={<Plug size={14}/>}
              disabled={busy || !status || !selectedCount} onClick={connect}>카메라 연결</UtilityAction>}
          </section>}
        {rec?.motion_status && !recording && <section className="sidebar-section"><span role="status">{rec.motion_status}</span>
          {rec.has_motion && <UtilityAction onClick={() => onAnalyze(rec.folder_name)}>이 촬영의 결과 보기</UtilityAction>}</section>}

        {tracking && <section className="sidebar-section demo-position" aria-label="실시간 위치 측정">
          <h2>{stereo?.tracking_method === "vision" ? "복원 기준점" : "물체 중심"} 위치 <small>CAM 01 FRD · mm{readings?.held_position && " · 직전값"}</small></h2>
          <div className="demo-axis-row">{axes.map((axis,i) => <div key={axis}>
            <b style={{color: colors[i]}}>{axis}</b><strong>{centerFrd?.[i]?.toFixed(1) ?? "—"}</strong></div>)}</div>
          <small>+X 렌즈 전방 · +Y 오른쪽 · +Z 아래</small>
          <h2>회전 <small>CAM 01 FRD</small></h2>
          <RotationModeSelect value={rotationMode} onChange={setRotationMode}/>
          <RotationReading sample={readings?.quaternion && !readings.held_rotation ? stereo.pose : null} mode={rotationMode}/>
          <small>{rotationPlots[rotationMode].description}</small>
          <small>기여 카메라　{stereo.pose?.used_slots?.map(s => `CAM 0${s}`).join(" · ") || "—"}</small>
          {hasSegment && rotationMode === "quaternion" && <>
            <small>구간 Quaternion · w/x/y/z {segmentQuaternion(readings?.segment_deg)?.map(v => v.toFixed(3)).join(" / ") ?? "—"}</small>
            <UtilityAction disabled={busy || !stereo.pose?.segment_deg || !readings?.segment_deg}
              onClick={() => void act("stereo.segment_reference")}>현재 자세에서 구간 시작</UtilityAction>
          </>}
          <details open={graphsOpen} onToggle={e => setGraphsOpen(e.currentTarget.open)}><summary>실시간 회전·변위 그래프</summary>
            {graphsOpen && <LivePlots key={stereo.calibration_id} stereo={stereo} rotationMode={rotationMode}/>}</details>
        </section>}

        {canShowScene && <section className="sidebar-section monitor-controls">
          <h2>보기</h2><div className="monitor-switch" role="group" aria-label="실시간 영상 선택">
            <UtilityAction active={mode === "split"} onClick={() => setMonitor("split")}>분할 보기</UtilityAction>
            <UtilityAction active={mode === "pose"} onClick={() => setMonitor("pose")}>3D 크게</UtilityAction>
            {tracking && <UtilityAction active={mode === "overlay"} onClick={() => setMonitor("overlay")}>추적 영상</UtilityAction>}</div>
          {mode === "split" && fourth?.connected && <label>네 번째 칸<UtilitySelect value={showFourth ? "camera" : "pose"}
            onChange={e => setFourthCamera(e.target.value === "camera")}><option value="pose">3D 자세</option><option value="camera">CAM 04 원본</option></UtilitySelect></label>}
          {tracking && <a href={API_BASE + "/api/stereo/stream"} target="_blank" rel="noreferrer">송출 열기 <ExternalLink size={12}/></a>}
        </section>}

        <section className="sidebar-section capture-settings">
          <button className="settings-toggle" aria-expanded={settings} aria-controls="capture-settings"
            onClick={() => setSettings(v => !v)}><SlidersHorizontal size={15}/>카메라 및 녹화 설정<ChevronDown size={14}/></button>
          {settings && <div id="capture-settings" className="sidebar-section">
            {!connected && <>
              <label>백엔드<UtilitySelect value={backend} disabled={busy} onChange={e => {setBackend(e.target.value); void scan(e.target.value);}}>
                <option>DirectShow</option><option>MSMF</option></UtilitySelect></label>
              <div className="sidebar-row-2"><label>해상도<UtilitySelect value={resolution} disabled={busy} onChange={e => setResolution(e.target.value)}>
                {["640x480","1280x720","1920x1080"].map(v => <option key={v}>{v}</option>)}</UtilitySelect></label>
              <label>요청 FPS<UtilitySelect value={fps} disabled={busy} onChange={e => setFps(e.target.value)}>
                <option>15</option><option>30</option></UtilitySelect></label></div>
              <label>추가 원본 · CAM 04<UtilitySelect value={selection[4] ?? none} disabled={busy}
                onChange={e => setSelection({...selection,4:e.target.value})}>
                {deviceOptions.map(d => <option key={d.value} value={d.value}>{d.label}</option>)}</UtilitySelect></label>
              <UtilityAction disabled={busy} icon={<RefreshCw size={14}/>} onClick={() => void scan(backend, selection)}>장치 다시 찾기</UtilityAction>
            </>}
            {connected && <>
              <small>{sources.map(s => `CAM 0${s.slot} · ${s.size_px?.join("×") || s.status}`).join(" / ")}</small>
              <UtilityAction disabled={busy || recording} onClick={() => void act("camera.disconnect")}>카메라 연결 해제</UtilityAction></>}
            {stereo && !recording && ["needs_calibration","ready"].includes(stereo.phase) &&
              <UtilityAction disabled={!ready || busy} onClick={() => void act("stereo.calibrate")}>{stereo.calibration_id ? "체커보드 다시 보정" : "세 카메라 보정 시작"}</UtilityAction>}
            <label>저장 폴더<UtilityInput value={directory} onChange={e => setSaveDir(e.target.value)} disabled={recording}/></label>
            <label>촬영 메모<UtilityInput value={note} onChange={e => setNote(e.target.value)} disabled={recording}/></label>
            <UtilityAction disabled={!directory && !rec?.folder} icon={<FolderOpen size={14}/>}
              onClick={() => void act("system.open_folder", {path:rec?.folder || directory})}>저장 폴더 열기</UtilityAction>
            {stereo && !tracking && !recording && <UtilityAction disabled={busy || !rec?.ready} onClick={record}>원본만 녹화</UtilityAction>}
            {rec?.done && !rec.motion_status && <small>저장 완료 · {rec.folder_name}</small>}
            {recording && <small>저장 {rec!.total_written} · 누락 {rec!.total_dropped} 프레임</small>}
            {tracking && <small>책상 요 {readings?.table_yaw_deg?.toFixed(1) ?? "—"}°{readings?.held_rotation && " (직전값)"} · 확인된 회전 {readings?.turns ?? "—"}바퀴 ·
              프레임 시차 {readings?.skew_ms.toFixed(1) ?? "—"} ms{readings?.held_position && " (직전값)"}</small>}
            {tracking && stereo.assist_supported && <small>기본 회전 {stereo.primary_count}회 · 보조 {stereo.assist_enabled
              ? `채택 ${stereo.assist_count}회 / 후보 ${stereo.assist_status?.candidates ?? 0}회 · 축·중심 일치 ${stereo.assist_status?.agreements ?? 0}회`
              : "꺼짐"}{stereo.assist_status?.error && ` · 보조 처리 오류: ${stereo.assist_status.error}`}</small>}
          </div>}
        </section>
      </MaterialSurface>
    </div>
  </div>;
}
