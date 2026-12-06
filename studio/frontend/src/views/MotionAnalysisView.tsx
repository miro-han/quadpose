import React, { useEffect, useEffectEvent, useRef, useState } from "react";
import { Camera, Check, ChevronLeft, ChevronRight, Copy, Download,
  Film, Focus, Pause, Play, RefreshCw } from "lucide-react";
import { API_BASE, rpc } from "../api";
import { MaterialSurface } from "../ui";
import { recoveryLabel, type KeypointRecovery } from "./measurementStatus";
import { axes, AxisLegend, ChartPoint, colors, displacementPlot, frdVector, MotionChart, RotationModeSelect,
  RotationReading, rotationPlots, segmentQuaternion, type Quaternion, type RotationMode, timeLabel, XYZ } from "./MotionChart";
import { noCameras, noSlots, PoseScene, recentSceneSample, recordedOrientation, quaternionMatrix, type SceneCamera, type SceneReference, type SceneShape } from "./PoseScene";

type Take = { id: string; name: string; variant: string; created_at: string; duration: number; has_measurements?: boolean; can_compute_variants?: boolean };
type VariantStatus = { status: "idle" | "running" | "ready" | "error"; message?: string;
  completed?: number; total?: number; elapsed_s?: number; eta_s?: number | null };
type Sample = ChartPoint & { frame1: number | null; frame2: number | null; frame3?: number | null; center: XYZ | null; used_slots?: number[] | null; partial_slots?: number[]; partial_samples?: number | null;
  supplied_slots?: number[] | null; verified_slots?: number[] | null; keypoint_slots?: number[] | null;
  optical_q?: Quaternion | null; measured_rpy?: XYZ | null; source?: "primary" | "assist" | "position_only" | null; output_age_ms?: number | null };
type Replay = { phase: "ready" | "missing" | "building" | "error" | "unavailable"; message?: string };
type Data = { rows: Sample[]; cameras: boolean[]; camera_times?: (number[] | null)[]; rotation_frame_slot?: number | null;
  scene_reference?: SceneReference | null; scene_cameras?: SceneCamera[]; scene_shape?: SceneShape | null;
  scene_shape_id?: string | null; tracking_origin_mm?: XYZ | null; replay: Replay; keypoint_recovery?: KeypointRecovery | null };
const errorText = (err: unknown) => err instanceof Error ? err.message : String(err);
// tools.motion_replay exports at 24 Hz and renders the last frame at the take's end.
const replayFps = 24;
const readoutHz = 5;
const defaultViewerWidth = 49;
const analysisGroups: { label: string; methods: { id: string; label: string; description: string }[]; note?: string }[] = [
  { label: "촬영 기록", methods: [
    { id: "", label: "촬영 당시 추적 결과", description: "촬영 당시 저장된 위치 및 자세를 재생합니다." },
  ] },
  { label: "직육면체 자세 추정", methods: [
    { id: "online_stock", label: "기본 기하 추정", description: "다중 시점의 기하학적 관측을 이용하여 직육면체의 자세를 추정합니다." },
    { id: "online_hw", label: "개선된 실시간 추정", description: "비동기 관측과 서브픽셀 모서리 정합을 반영한 운영 추정기입니다." },
    { id: "offline_mocap", label: "오프라인 궤적 재구성", description: "촬영 전후의 영상 정보를 함께 활용하여 자세를 재검증하고 추적 공백을 보완합니다." },
  ] },
  { label: "부분 가림 대응 실험", note: "기본 운영 방식으로 채택되지 않은 연구 비교용입니다.", methods: [
    { id: "partial_proximity", label: "관측 근접성 기반 융합", description: "기존 추정의 투영 위치에 가까운 제3시점의 부분 관측을 활용합니다." },
    { id: "partial_geometric", label: "기하 일관성 기반 융합", description: "기하학적 대응 조건을 만족하는 부분 관측을 추가합니다." },
    { id: "partial_photometric", label: "기하·영상 외관 기반 융합", description: "기하 조건과 영상 외관을 함께 검증하여 부분 관측을 추가합니다." },
  ] },
  { label: "일반 강체 자세 추정", methods: [
    { id: "cad", label: "CAD 모델 기반 추정", description: "알려진 3차원 설계 형상과 영상 관측을 정합합니다." },
    { id: "vision", label: "영상 기반 형상 복원 및 추정", description: "다중 시점 영상에서 복원한 형상을 이용해 자세를 추정합니다." },
  ] },
];
const analysisMethodIds = new Set(analysisGroups.flatMap(group => group.methods.map(method => method.id)));
const sessionLabel = (take: Take) => take.created_at ? take.created_at.slice(0, 19).replace("T", " ") : take.name;
const cameraNames = (slots: number[]) => "CAM " + slots.map(s => String(s).padStart(2, "0")).join(" · ");
const interpolated = (sample: Sample, offline: boolean) => offline && sample.source === "assist" && sample.used_slots?.length === 0;

function AnalysisProgress({ job }: { job: VariantStatus }) {
  const fraction = job.total ? (job.completed ?? 0) / job.total : undefined;
  const clock = (seconds: number) => timeLabel(Math.round(seconds)).split(".")[0];
  return <div className="analysis-progress">
    <span>{job.message || "분석 준비"}{fraction !== undefined && ` · ${Math.floor(fraction * 100)}%`}</span>
    <progress aria-label={job.message || "분석 진행률"} value={fraction} max={1}/>
    {job.elapsed_s != null && <small>경과 {clock(job.elapsed_s)}{job.eta_s != null && ` · 단계 잔여 약 ${clock(job.eta_s)}`}</small>}
  </div>;
}

function measurementState(sample: Sample | null, cameraCount: number, offline: boolean) {
  if (!sample?.delta && !sample?.center) return "측정 보류";
  if (interpolated(sample, offline)) return "궤적 보간";
  const count = sample.used_slots?.length;
  const method = count === 2 && cameraCount === 3 ? "2시점 fallback" : count ? count + "시점 추정" : "측정됨";
  return [sample.source === "position_only" ? "위치만 측정" : method,
    sample.keypoint_slots?.length && "특징점 재획득", sample.verified_slots?.length && sample.verified_slots.length + "시점 검증",
    sample.partial_slots?.length && "부분 관측 보정"].filter(Boolean).join(" · ");
}

function sampleIndex(rows: Sample[] | number[], t: number) {
  let lo = 0, hi = rows.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    const item = rows[mid];
    if ((typeof item === "number" ? item : item.t) <= t + 1e-7) lo = mid + 1; else hi = mid;
  }
  return lo - 1;
}

function recentReading(rows: Sample[], index: number, t: number, field: "center" | "take_delta" | "quaternion" | "heading" | "segment") {
  let segmentId = rows[index]?.segment_id;
  for (let i = index; i >= 0 && recentSceneSample(rows[i], t); i--) {
    const sample = rows[i];
    if (field === "segment" && sample.segment_id != null) {
      segmentId ??= sample.segment_id;
      if (sample.segment_id !== segmentId) break;
    }
    if (sample[field] != null) return sample;
  }
}

const framesOf = (row: Sample | undefined, count: number) => count === 3
  ? [row?.frame1, row?.frame2, row?.frame3] : [row?.frame1, row?.frame2];

function SourceFrame({ url, slot, index }: { url: string; slot: number; index: number | null }) {
  const screen = useRef<HTMLDivElement>(null);
  const request = useRef<(frame: number | null) => void>(() => {});
  const [shown, setShown] = useState<number | null>(null);
  const [failed, setFailed] = useState<number | null>(null);
  useEffect(() => {
    const target = screen.current!;
    let desired: number | null = null, busy = false, active = true;
    function load(frame: number) {
      busy = true;
      const img = new Image();
      img.alt = `카메라 ${slot} 원본 프레임 ${frame}`;
      const finish = (ok: boolean) => {
        if (!active) return;
        busy = false;
        if (desired === null) return;
        if (ok) {
          target.replaceChildren(img);
          setShown(frame);
          setFailed(null);
        } else if (frame === desired) {
          target.replaceChildren();
          setShown(null);
          setFailed(frame);
        }
        if (desired !== frame) load(desired);
      };
      img.onload = () => finish(true);
      img.onerror = () => finish(false);
      img.src = url + "/frame/" + slot + "/" + frame + ".jpg";
    }
    request.current = frame => {
      desired = frame;
      if (frame === null) {
        target.replaceChildren();
        setShown(null);
      } else if (!busy) load(frame);
    };
    return () => { active = false; };
  }, [url, slot]);
  useEffect(() => { request.current(index); }, [index, url, slot]);
  return <figure className="source-frame">
    <div ref={screen}/>{shown === null && <span>{index === null ? "원본 프레임 없음" : failed === index ? "원본 프레임 읽기 실패" : "원본 프레임 불러오는 중"}</span>}
    <figcaption>CAM 0{slot}<b>{shown == null ? "—" : "#" + shown}</b></figcaption>
  </figure>;
}

function ResultDivider({width, onChange}: {width: number; onChange: (value: number) => void}) {
  const min = 38, max = 64;
  const resize = (value: number) => onChange(Math.max(min, Math.min(max, Math.round(value))));
  return <div className="result-divider" role="separator" tabIndex={0} aria-label="뷰어 폭 조절"
    aria-orientation="vertical" aria-controls="result-viewer" aria-valuemin={min} aria-valuemax={max}
    aria-valuenow={width} aria-valuetext={width + "%"} title="드래그 또는 방향키로 폭 조절 · 두 번 눌러 초기화"
    onPointerDown={e => { if (e.button === 0) { e.currentTarget.focus(); e.currentTarget.setPointerCapture(e.pointerId); } }}
    onPointerMove={e => {
      const divider = e.currentTarget;
      if (!divider.hasPointerCapture(e.pointerId)) return;
      const grid = divider.parentElement!.getBoundingClientRect();
      resize(100 * (e.clientX - grid.left - divider.offsetWidth / 2) / grid.width);
    }}
    onDoubleClick={() => onChange(defaultViewerWidth)}
    onKeyDown={e => {
      const target = {ArrowLeft: width - 1, ArrowRight: width + 1, Home: min, End: max}[e.key];
      if (target !== undefined) { e.preventDefault(); resize(target); }
    }}/>;
}

function HeldLabel({held}: {held: boolean}) {
  return <span style={{visibility: held ? "visible" : "hidden"}} aria-hidden={!held}> · 직전값</span>;
}

function ResultCharts({rows, end, t, onSeek, rotationMode, onRotationMode}: {
  rows: Sample[]; end: number; t: number; onSeek: (time: number) => void;
  rotationMode: RotationMode; onRotationMode: (mode: RotationMode) => void;
}) {
  const positionCount = React.useMemo(() => rows.filter(r => r.take_delta != null).length, [rows]);
  const hasRotation = React.useMemo(() => rows.some(r => r[rotationMode] != null), [rows, rotationMode]);
  const quantities = ["take_delta", rotationMode] as const;
  return <MaterialSurface as="section" opticalEffects={false} className="motion-card chart-card" aria-label="촬영 그래프">
    <header className="motion-head"><h2>촬영 그래프</h2><small>위치 측정 {positionCount}회</small></header>
    {quantities.map(quantity => {
      const isPosition = quantity === "take_delta";
      const {title, unit} = isPosition ? displacementPlot : rotationPlots[quantity];
      return <section className="result-plot" key={isPosition ? "position" : "rotation"} aria-label={title}>
      <header>{isPosition ? <h3>{title} · CAM 01 FRD <small>{unit}</small></h3> :
        <div className="rotation-mode"><RotationModeSelect value={rotationMode} onChange={onRotationMode}/>
          <small>CAM 01 FRD {unit}</small></div>}<AxisLegend quantity={quantity}/></header>
      <div className="plot-area"><MotionChart rows={rows} quantity={quantity} end={end} cursor={t} onSeek={onSeek}
        showTime={!isPosition} fitHeight/>
        {!(isPosition ? positionCount : hasRotation) && <span className="plot-empty">{isPosition ? "기록된 위치 없음" : "회전 측정 또는 기준 자세 없음"}</span>}
      </div>
    </section>})}
    <footer className="chart-footer">{rotationPlots[rotationMode].description} 점선은 회전 이력 단절을 표시합니다.</footer>
  </MaterialSurface>;
}

function MeasurementPlayer({ take, data, viewerWidth, onResize }: {
  take: Take; data: Data; viewerWidth: number; onResize: (value: number) => void;
}) {
  const [segmentRows, setSegmentRows] = useState<{ data: Data; rows: Sample[] } | null>(null);
  const rows = segmentRows?.data === data ? segmentRows.rows : data.rows;
  const [segmentBusy, setSegmentBusy] = useState(false);
  const hasSegment = React.useMemo(() => data.rotation_frame_slot === 1 && data.rows.some(r => r.segment != null), [data]);
  const [replay, setReplay] = useState(data.replay);
  const positions = React.useMemo(() => data.rows.filter(r => r.delta || r.center), [data.rows]);
  const measurements = React.useMemo(() => take.variant === "offline_mocap"
    ? positions.filter(sample => !interpolated(sample, true)) : positions, [positions, take.variant]);
  const poses = React.useMemo(() => positions.filter(r => r.optical_q || r.measured_rpy), [positions]);
  const firstPosition = positions[0], firstPose = poses[0];
  const hasSlots = React.useMemo(() => data.rows.some(r => r.used_slots != null), [data.rows]);
  const hasSource = React.useMemo(() => data.rows.some(r => r.source != null), [data.rows]);
  const hasScene = firstPosition != null || !!data.scene_cameras?.length;
  const [mode, setMode] = useState<"pose" | "replay" | "raw">(hasScene && take.has_measurements !== false ? "pose"
    : !data.cameras.some(Boolean) && data.replay.phase === "ready" ? "replay" : "raw");
  const [details, setDetails] = useState(false);
  const [t, setTime] = useState(firstPose?.t ?? firstPosition?.t ?? rows[0]?.t ?? 0);
  const [playing, setPlaying] = useState(false);
  const [basis, setBasis] = useState<"take_delta" | "center">("take_delta");
  const [rotationMode, setRotationMode] = useState<RotationMode>("accumulated");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [requesting, setRequesting] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const current = useRef(t);
  const playbackStart = useRef(t);
  const loadedData = useRef(data);
  const end = Math.max(take.duration, rows.at(-1)?.t ?? 0);
  const url = API_BASE + "/api/motion/" + take.id;
  const index = sampleIndex(rows, t);
  const row = rows[index] && t - rows[index].t <= .35 ? rows[index] : undefined;
  // Look up each component on the playhead clock so reverse seeks never inherit a future pose.
  const position = recentSceneSample(positions[sampleIndex(positions, t)], t);
  const pose = recentSceneSample(poses[sampleIndex(poses, t)], t);
  const rotation = React.useMemo(() => pose?.optical_q ? quaternionMatrix(pose.optical_q) : recordedOrientation(pose?.measured_rpy ?? null, data.scene_reference),
    [pose, data.scene_reference]);
  const readoutTime = playing
    ? playbackStart.current + Math.floor(Math.max(0, t - playbackStart.current) * readoutHz) / readoutHz : t;
  const readoutIndex = playing ? sampleIndex(rows, readoutTime) : index;
  const readoutRow = recentSceneSample(rows[readoutIndex], readoutTime);
  const coords = recentReading(rows, readoutIndex, readoutTime, basis);
  const heading = recentReading(rows, readoutIndex, readoutTime, "heading");
  const segment = hasSegment ? recentReading(rows, readoutIndex, readoutTime, "segment") : undefined;
  const xyz = basis === "center" ? frdVector(coords?.center) : coords?.take_delta;
  const metadata = readoutRow;
  const readoutFrames = framesOf(metadata, data.cameras.length);
  const hasCenter = React.useMemo(() => rows.some(row => row.center !== null), [rows]);
  async function startSegment() {
    if (!readoutRow?.rotation || segmentBusy) return;
    seek(readoutRow.t); setSegmentBusy(true); setError("");
    try {
      const updated = await rpc<Data>("motion.samples", { id: take.id, segment_start: readoutRow.t });
      setSegmentRows({data, rows: updated.rows});
    } catch (err) { setError(errorText(err)); }
    finally { setSegmentBusy(false); }
  }
  const lastFrame = Math.max(0, Math.ceil(take.duration * replayFps) - 1);
  const replayTime = (frame: number) => frame >= lastFrame ? take.duration : frame / replayFps;

  function alignReplay(value: number) {
    if (!video.current?.readyState) return;
    const indexAt = (time: number) => {
      const index = sampleIndex(rows, time);
      return index >= 0 && time - rows[index].t <= .35 ? index : -1;
    };
    const frame = Math.min(lastFrame, Math.floor(value * replayFps));
    const wanted = indexAt(value);
    const match = [frame, frame + 1, frame - 1].find(n =>
      n >= 0 && n <= lastFrame && indexAt(replayTime(n)) === wanted);
    if (match === undefined) {
      setMode("raw");
      setNotice("이 측정 시점은 원본 프레임에서 확인할 수 있습니다.");
    } else {
      video.current.currentTime = match / replayFps;
    }
  }

  function update(value: number) {
    current.current = value;
    setTime(value);
  }
  function stop() {
    video.current?.pause();
    setPlaying(false);
  }
  useEffect(() => {
    if (loadedData.current === data) return;
    loadedData.current = data;
    stop();
    setSegmentRows(null);
    setReplay(data.replay);
    setNotice("");
    setError("");
    const nextEnd = Math.max(take.duration, data.rows.at(-1)?.t ?? 0);
    const clamped = Math.min(nextEnd, Math.max(0, current.current));
    if (clamped !== current.current) update(clamped);
    const nextHasScene = data.rows.some(r => r.delta || r.center) || !!data.scene_cameras?.length;
    const nextHasCenter = data.rows.some(r => r.center !== null);
    setBasis(prev => prev === "center" && !nextHasCenter ? "take_delta" : prev);
    setMode(prev => {
      if (prev === "replay" && data.replay.phase !== "ready") return nextHasScene ? "pose" : "raw";
      if (prev === "pose" && !nextHasScene) return !data.cameras.some(Boolean) && data.replay.phase === "ready" ? "replay" : "raw";
      return prev;
    });
  }, [take.id, take.duration, data]);
  function seek(value: number) {
    stop(); setNotice("");
    const next = Math.min(end, Math.max(0, value));
    update(next);
    alignReplay(next);
  }
  const measuredIndex = sampleIndex(measurements, t);
  const previous = measurements[measuredIndex] && t > measurements[measuredIndex].t + 1e-7
    ? measuredIndex : measuredIndex - 1;
  function jumpSample(step: number) {
    const sample = measurements[step < 0 ? previous : measuredIndex + 1];
    if (sample) seek(sample.t);
  }
  async function togglePlay() {
    if (playing) { stop(); return; }
    if (current.current >= end - .001) seek(0);
    setNotice(""); setError("");
    if (mode === "replay" && video.current) {
      try { await video.current.play(); } catch (err) { setError(errorText(err)); return; }
    }
    playbackStart.current = current.current;
    setPlaying(true);
  }
  const playbackKey = useEffectEvent((e: KeyboardEvent) => {
    if (document.hidden || e.defaultPrevented || e.isComposing || e.ctrlKey || e.metaKey || e.altKey ||
        (e.target !== document.body && !(e.target instanceof Element && e.target.matches(".result-workspace"))) ||
        document.querySelector('dialog[open], [aria-modal="true"], .demo-tools[open]')) return;
    switch (e.key) {
      case "ArrowLeft": case "ArrowRight": {
        const step = e.key === "ArrowLeft" ? -1 : 1;
        if (e.shiftKey) seek(current.current + step); else jumpSample(step);
        break;
      }
      case "Home": seek(0); break;
      case "End": seek(end); break;
      case " ": if (!e.repeat) void togglePlay(); break;
      default: return;
    }
    e.preventDefault();
  });
  useEffect(() => {
    window.addEventListener("keydown", playbackKey);
    return () => window.removeEventListener("keydown", playbackKey);
  }, []);
  useEffect(() => {
    if (!playing) return;
    const initial = performance.now(), origin = current.current;
    let frame = 0;
    const tick = () => {
      const next = mode === "replay" && video.current
        ? replayTime(Math.floor(video.current.currentTime * replayFps + .0001))
        : origin + (performance.now() - initial) / 1000;
      update(Math.min(next, end));
      if (next >= end) { setPlaying(false); return; }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, mode, end]);
  useEffect(() => {
    if (replay.phase !== "building") return;
    let active = true;
    let timer: number;
    const check = async () => {
      try {
        const state = await rpc<Replay>("motion.replay_status", { id: take.id });
        if (!active) return;
        setReplay(state);
        if (state.phase === "building") timer = window.setTimeout(check, 1000);
      } catch (err) {
        if (active) { setError(errorText(err)); timer = window.setTimeout(check, 3000); }
      }
    };
    timer = window.setTimeout(check, 1000);
    return () => { active = false; clearTimeout(timer); };
  }, [replay.phase, take.id]);
  async function build() {
    setRequesting(true); setError("");
    try { setReplay(await rpc<Replay>("motion.replay", { id: take.id })); }
    catch (err) { setError(errorText(err)); }
    finally { setRequesting(false); }
  }
  async function copy() {
    if (!xyz || !coords) return;
    const prefix = basis === "center" ? "frd_center" : "frd_delta";
    const header = ["time_s", ...readoutFrames.map((_,i) => `camera${i+1}_frame`), ...axes.map(a => prefix + "_" + a.toLowerCase() + "_mm")];
    try {
      await navigator.clipboard.writeText(header.join("\t") + "\n"
        + [coords.t, ...readoutFrames, ...xyz].join("\t"));
      setNotice("열 이름과 좌표를 복사했습니다.");
    } catch { setError("클립보드에 접근할 수 없습니다. 전체 CSV에서 선택한 프레임을 확인하세요."); }
  }
  const frames = framesOf(row, data.cameras.length);
  const raw = frames.map((matched, slot) => {
    const times = data.camera_times?.[slot];
    if (!times) return matched;
    const i = sampleIndex(times, t);
    return i >= 0 && t - times[i] <= .35 ? i : null;
  });
  const rawFrames = <div className="source-pair" style={{gridTemplateColumns:`repeat(${frames.length},minmax(0,1fr))`}}>{raw.map((frame, i) =>
    <SourceFrame key={i} url={url} slot={i + 1} index={data.cameras[i] ? frame ?? null : null} />)}</div>;
  return <>
    <div className="analysis-grid" style={{"--viewer-width": viewerWidth + "%"} as React.CSSProperties}>
      <div className="result-viewer" id="result-viewer">
        <MaterialSurface as="section" opticalEffects={false} className="motion-card video-card">
          <header className="motion-head"><h2>{mode === "pose" ? "물체 움직임" : "촬영 영상"}</h2>
            <div className="motion-switch" aria-label="영상 선택">
              {hasScene && <button aria-pressed={mode === "pose"} onClick={() => { stop(); setMode("pose"); }}>3D 자세</button>}
              <button aria-pressed={mode === "raw"} onClick={() => { stop(); setMode("raw"); }}>원본 {frames.length}대</button>
              <button aria-pressed={mode === "replay"} disabled={replay.phase !== "ready"}
                onClick={() => { stop(); setMode("replay"); }}>분석 영상</button>
            </div></header>
          {mode === "pose" ? <PoseScene delta={position?.delta ?? null} rotation={rotation} reference={data.scene_reference ?? null}
            center={position?.center ?? null} trackingOrigin={data.tracking_origin_mm ?? null} shape={data.scene_shape} shapeId={data.scene_shape_id}
            cameras={data.scene_cameras ?? noCameras} usedSlots={row?.used_slots ?? (hasSlots ? noSlots : null)} archived
            heldPosition={!!position && !(row?.delta || row?.center)} heldRotation={!!pose && !row?.optical_q && !row?.measured_rpy}
            normalized={!!firstPose && !firstPose.optical_q && !data.scene_reference}
            positionOnlyArchive={!firstPose} trail={rows} until={rows[index]?.t ?? -Infinity}/>
            : mode === "replay" ? <video ref={video} className="replay-screen" playsInline preload="auto"
            aria-label="카메라 영상과 자세 그래프를 합성한 분석 영상" src={url + "/motion_replay.mp4"}
            onLoadedMetadata={() => alignReplay(current.current)}
            onEnded={() => { setPlaying(false); update(end); }}
            onError={() => { stop(); setMode("raw"); setError("분석 영상 재생에 실패했습니다. 원본 프레임을 표시합니다."); }}/>
            : <div className="raw-screen">{rawFrames}</div>}
          <div className="transport">
            <button className="play-button" aria-label={playing ? "일시 정지" : "재생"} onClick={() => void togglePlay()}>
              {playing ? <Pause/> : <Play/>}</button>
            <button aria-label="이전 측정 샘플" disabled={!measurements[previous]}
              onClick={() => jumpSample(-1)}><ChevronLeft/></button>
            <button aria-label="다음 측정 샘플" disabled={!measurements[measuredIndex + 1]} onClick={() => jumpSample(1)}><ChevronRight/></button>
            <input type="range" aria-label="재생 시점" aria-valuetext={timeLabel(t)} min={0} max={end} step=".001"
              value={t} onChange={e => seek(+e.target.value)}/>
            <time>{timeLabel(t)} <small>/ {timeLabel(end)}</small></time>
          </div>
          <small className="playback-keys">← → 측정 샘플 · Shift + ← → 1초 · Space 재생/정지 · Home / End 처음/끝</small>
        </MaterialSurface>
        <MaterialSurface as="aside" opticalEffects={false} className="motion-card readout-card">
          <header className="motion-head"><h2><Focus/>선택 시점 좌표</h2><span className={"measure-state " + (metadata?.center || metadata?.delta ? "valid" : "")}>
            {measurementState(metadata, data.cameras.length, take.variant === "offline_mocap")}{coords && coords !== readoutRow && " · 직전 좌표"}</span>
            <select aria-label="좌표 기준" value={basis}
              onChange={e => { setBasis(e.target.value as typeof basis); setNotice(""); }}>
              <option value="take_delta">촬영 시작점 대비 변위</option>
              <option value="center" disabled={!hasCenter}>카메라 1 기준 {data.scene_shape_id?.startsWith("step-") ? "설계 체적 중심" : data.scene_shape_id ? "복원 기준점" : "중심"} 위치{!hasCenter ? " · 기록 없음" : ""}</option>
            </select></header>
          <div className="coordinate-body">
            <div className="axis-values">{axes.map((axis, i) => <div key={axis}>
              <b style={{ color: colors[i] }}>{basis === "take_delta" ? "Δ" : ""}{axis}</b>
              <strong>{xyz ? xyz[i].toFixed(2) : "—"}</strong><small>mm</small></div>)}</div>
            <div className="readout-meta">
              <div className="sample-stamp"><span>CAM 01 FRD · 좌표 측정 시각</span><b>{coords ? timeLabel(coords.t) : "—"}</b></div>
              <div className="sample-stamp"><span>책상 위 회전<HeldLabel held={!!heading && heading !== readoutRow}/></span><b>{heading ? heading.heading.toFixed(1)+"°" : "—"}</b></div>
              {hasSegment && <div className="sample-stamp angle-reading"><span>구간 쿼터니언 · w/x/y/z<HeldLabel held={!!segment && segment !== readoutRow}/></span>
                <b>{segmentQuaternion(segment?.segment)?.map(v => v.toFixed(3)).join(" / ") ?? "—"}</b></div>}
              <div className="rotation-readout"><div className="sample-stamp">
                <span>{rotationPlots[rotationMode].title} · CAM 01 FRD</span><b>{row?.[rotationMode] ? timeLabel(row.t) : "—"}</b>
              </div><RotationReading sample={row} mode={rotationMode}/></div>
            </div>
            <details className="result-details" onToggle={e => setDetails(e.currentTarget.open)}>
              <summary>측정 상세</summary>
              <p className="coordinate-note">CAM 01 기준 +X는 렌즈 전방, +Y는 오른쪽, +Z는 아래입니다.</p>
              {hasSource && <div className="sample-stamp"><span>측정 방식</span><b>{metadata?.source ? { primary: "기본 추정", assist: take.variant === "offline_mocap" ? "오프라인 복원" : "보조 융합", position_only: "위치만" }[metadata.source] : "—"}
                {metadata?.output_age_ms != null && ` · 출력까지 ${metadata.output_age_ms.toFixed(0)} ms`}</b></div>}
              {data.keypoint_recovery && <div className="sample-stamp"><span>CAD 추정기</span><b title={data.keypoint_recovery.error ?? undefined}>{recoveryLabel(data.keypoint_recovery)}</b></div>}
              {hasSlots && <div className="sample-stamp"><span>측정 카메라</span><b>{metadata?.used_slots?.length ? cameraNames(metadata.used_slots) : "—"}</b></div>}
              {!!metadata?.supplied_slots?.length && <div className="sample-stamp"><span>공급된 영상</span><b>{cameraNames(metadata.supplied_slots)}</b></div>}
              {!!metadata?.keypoint_slots?.length && <div className="sample-stamp"><span>특징점 재획득</span><b>{cameraNames(metadata.keypoint_slots)}</b></div>}
              {!!metadata?.verified_slots?.length && <div className="sample-stamp"><span>독립 실루엣 검증</span><b>{cameraNames(metadata.verified_slots)}</b></div>}
              {!!metadata?.partial_slots?.length && <div className="sample-stamp"><span>부분 관측 보정</span>
                <b>CAM {metadata.partial_slots.map(s => String(s).padStart(2,"0")).join(" · ")} · {metadata.partial_samples}</b>
              </div>}
              <div className="sample-stamp"><span>카메라별 프레임</span><b>{readoutFrames.map(f => f ?? "—").join(" / ")}</b></div>
              {details && mode === "replay" && <div className="source-inspect"><h3>같은 시점의 원본</h3>{rawFrames}</div>}
            </details>
            <div className="result-exports">
              {hasSegment && <button disabled={segmentBusy || !readoutRow?.rotation} onClick={() => void startSegment()}>이 시점에서 구간 시작</button>}
              <button disabled={!xyz} onClick={() => void copy()}><Copy/>표시 좌표 복사</button>
              {take.has_measurements !== false && <>
                <a download href={url + "/motion_frd.csv"}><Download/>그래프 FRD 좌표 CSV</a>
                <a download href={url + "/motion_pose.csv"}><Download/>원본 측정 CSV</a>
              </>}
              {replay.phase === "ready" ? <a href={url + "/motion_replay.mp4"} download={take.name + ".mp4"}><Download/>분석 MP4 저장</a>
                : replay.phase === "unavailable" ? take.has_measurements !== false && <small>분석 영상 생성에 필요한 원본 파일이 없습니다.</small>
                : <button disabled={requesting || replay.phase === "building"} onClick={() => void build()}><Film/>
                  {replay.phase === "building" ? "분석 영상 생성 중…" : replay.phase === "error" ? "MP4 생성 다시 시도" : "분석 MP4 만들기"}</button>}
            </div>
            {notice && <small role="status"><Check size={13}/> {notice}</small>}
          </div>
        </MaterialSurface>
      </div>
      <ResultDivider width={viewerWidth} onChange={onResize}/>
      <ResultCharts rows={rows} end={end} t={t} rotationMode={rotationMode} onRotationMode={setRotationMode} onSeek={value => {
          const i = sampleIndex(rows, value);
          const nearest = i < 0 ? rows[0] : rows[i + 1] && rows[i + 1].t - value < value - rows[i].t ? rows[i + 1] : rows[i];
          if (nearest && Math.abs(nearest.t - value) <= .35) seek(nearest.t); else seek(value);
      }}/>
    </div>
    {(error || replay.message) && <div role="alert" className="studio-error-banner">{error || replay.message}</div>}
  </>;
}

export function MotionAnalysisView({ initialFolder, onCapture }: { initialFolder: string; onCapture: () => void }) {
  const [viewerWidth, setViewerWidth] = useState(defaultViewerWidth);
  const [takes, setTakes] = useState<Take[]>([]);
  const [selected, setSelected] = useState("");
  const [loaded, setLoaded] = useState<{ takeId: string; takeName: string; data: Data } | null>(null);
  const [pendingVariant, setPendingVariant] = useState<string | null>(null);
  const [computeRequest, setComputeRequest] = useState<{id: string; variant: string} | null>(null);
  const [variantStatus, setVariantStatus] = useState<VariantStatus>({ status: "idle" });
  const autoSelectRef = useRef<{ name: string; variant: string } | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [revision, setRevision] = useState(0);
  const pointerSelect = useRef<HTMLSelectElement | null>(null);

  const sessions = React.useMemo(() => {
    const groups = new Map<string, { name: string; label: string; canCompute: boolean; variants: Take[] }>();
    for (const item of takes) {
      let group = groups.get(item.name);
      if (!group) {
        group = { name: item.name, label: sessionLabel(item), canCompute: !!item.can_compute_variants, variants: [] };
        groups.set(item.name, group);
      } else if (item.can_compute_variants) {
        group.canCompute = true;
      }
      group.variants.push(item);
    }
    return Array.from(groups.values());
  }, [takes]);

  useEffect(() => {
    let active = true;
    setLoading(true); setError("");
    rpc<Take[]>("motion.list").then(items => {
      if (!active) return;
      setTakes(items);
      const target = autoSelectRef.current;
      const created = target ? items.find(item => item.name === target.name && item.variant === target.variant) : undefined;
      if (created) {
        autoSelectRef.current = null;
        setComputeRequest(null);
        setPendingVariant(null);
        setVariantStatus({ status: "idle" });
      }
      setSelected(old => created?.id
        ?? items.find(item => item.id === old)?.id
        ?? items.find(item => item.name === initialFolder && item.variant === "")?.id
        ?? items.find(item => item.name === initialFolder)?.id
        ?? items[0]?.id ?? "");
    }).catch(err => { if (active) setError(errorText(err)); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [revision, initialFolder]);

  const take = takes.find(item => item.id === selected);

  useEffect(() => {
    let active = true;
    if (!selected || !take) {
      setLoaded(null);
      return;
    }
    setLoaded(prev => prev && prev.takeName === take.name ? prev : null);
    rpc<Data>("motion.samples", { id: selected }).then(payload => {
      if (active) setLoaded({ takeId: selected, takeName: take.name, data: payload });
    }).catch(err => { if (active) setError(errorText(err)); });
    return () => { active = false; };
  }, [selected, take?.name, revision]);

  useEffect(() => {
    if (!take || !pendingVariant) {
      setVariantStatus({ status: "idle" });
      return;
    }
    let active = true;
    let timer: number;
    const poll = async (start = false) => {
      try {
        const method = start ? "motion.generate_variant" : "motion.variant_status";
        const res = await rpc<VariantStatus>(method, { id: take.id, variant: pendingVariant });
        if (!active) return;
        setVariantStatus(res);
        if (res.status === "running") {
          timer = window.setTimeout(() => void poll(), 1000);
        } else if (res.status === "ready") {
          autoSelectRef.current = { name: take.name, variant: pendingVariant };
          setRevision(n => n + 1);
        }
      } catch (err) {
        if (active) setVariantStatus({ status: "error", message: errorText(err) });
      }
    };
    const start = computeRequest?.id === take.id && computeRequest.variant === pendingVariant;
    setVariantStatus({ status: start ? "running" : "idle" });
    void poll(start);
    return () => { active = false; clearTimeout(timer); };
  }, [take?.id, take?.name, pendingVariant, computeRequest]);

  const currentSession = sessions.find(s => s.name === take?.name);
  const existingVariants = currentSession?.variants ?? [];
  const savedMethodIds = new Set(existingVariants.map(item => item.variant));
  const selectedAlgorithm = pendingVariant ?? take?.variant ?? "";
  const videoOnly = selectedAlgorithm === "" && take?.has_measurements === false;
  const selectedGroup = currentSession && analysisGroups.find(group => group.methods.some(method => method.id === selectedAlgorithm));
  const selectedMethod = selectedGroup && selectedGroup.methods.find(method => method.id === selectedAlgorithm);
  const computing = variantStatus.status === "running";
  const data = loaded && take && loaded.takeName === take.name ? loaded.data : null;
  const displayTake = data ? takes.find(item => item.id === loaded?.takeId) : undefined;
  const hasPlayer = displayTake && data && (data.rows.length > 0 || data.camera_times?.some(times => times?.length) || !!data.scene_cameras?.length);
  return <div className="motion-workspace result-workspace" role="region" aria-label="촬영 결과 재생" tabIndex={0}
    onPointerDownCapture={e => {
      pointerSelect.current = e.target instanceof HTMLSelectElement ? e.target : null;
    }}
    onKeyDownCapture={() => { pointerSelect.current = null; }}
    onChange={e => {
      if (pointerSelect.current && pointerSelect.current === e.nativeEvent.target) {
        pointerSelect.current = null;
        e.currentTarget.focus({preventScroll: true});
      }
    }}
    onClick={e => {
      if (!e.detail || !(e.target instanceof Element) ||
          e.target.closest('select, label, textarea, input:not([type="range"]), [contenteditable], [role="separator"], [role="dialog"]')) return;
      e.currentTarget.focus({preventScroll: true});
    }}><div className="motion-content">
    <header className="result-heading">
    <div className="take-toolbar">
      <label><span>촬영 세션</span>
        <select aria-label="촬영 세션" disabled={!sessions.length} value={take?.name ?? ""}
          onChange={e => {
            const group = sessions.find(s => s.name === e.target.value);
            if (!group || group.name === take?.name) return;
            const preferred = group.variants.find(v => v.variant === "") ?? group.variants[0];
            autoSelectRef.current = null;
            setComputeRequest(null);
            setPendingVariant(null);
            setVariantStatus({ status: "idle" });
            setLoaded(null);
            setError("");
            setSelected(preferred.id);
          }}>
          {!sessions.length && <option value="">선택 가능한 촬영 없음</option>}
          {sessions.map(group => <option key={group.name} value={group.name}>{group.label}</option>)}
        </select>
      </label>
      <label><span>분석 방식</span>
        <select aria-label="분석 방식" aria-describedby={selectedMethod ? "analysis-method-description" : undefined}
          disabled={!currentSession} value={selectedAlgorithm}
          onChange={e => {
            const chosen = e.target.value;
            autoSelectRef.current = null;
            setComputeRequest(null);
            setVariantStatus({ status: "idle" });
            setError("");
            const existing = existingVariants.find(item => item.variant === chosen);
            if (existing) {
              setPendingVariant(null);
              if (existing.id !== selected) setSelected(existing.id);
            } else {
              setPendingVariant(chosen);
            }
          }}>
          {!currentSession && <option value="">—</option>}
          {analysisGroups.map(({ label, methods }) => {
            const available = methods.filter(({ id }) => savedMethodIds.has(id) || (id !== "" && currentSession?.canCompute));
            return available.length > 0 && <optgroup key={label} label={label}>
              {available.map(({ id, label: name }) => <option key={id} value={id}>
                {id === "" && existingVariants.find(v => v.variant === "")?.has_measurements === false ? "촬영 원본 영상" : name}
                {id && (savedMethodIds.has(id) ? " · 저장됨" : id === selectedAlgorithm && computing ? " · 계산 중" : " · 미계산")}
              </option>)}
            </optgroup>;
          })}
          {existingVariants.filter(item => !analysisMethodIds.has(item.variant)).map(({ id, variant }) =>
            <option key={id} value={variant}>{variant === "specimen" ? "수동 모델 실험" : variant}</option>)}
        </select>
      </label>
      {selectedMethod && <p className="analysis-method-description" id="analysis-method-description">
        {videoOnly ? "촬영 당시의 원본 카메라 영상을 재생합니다." : selectedMethod.description}{selectedGroup.note && <> {selectedGroup.note}</>}
      </p>}
      {pendingVariant && take && (computing ? <AnalysisProgress job={variantStatus}/>
        : <button onClick={() => setComputeRequest({id: take.id, variant: pendingVariant})}>계산 실행</button>)}
      <button aria-label="촬영 목록 새로고침" onClick={() => setRevision(n => n + 1)}><RefreshCw/></button>
      {take && take.has_measurements !== false && !hasPlayer && <a className="csv-link" download href={API_BASE + "/api/motion/" + take.id + "/motion_pose.csv"}><Download/>원본 측정 CSV</a>}
    </div></header>
    {(error || (variantStatus.status === "error" && variantStatus.message)) && (
      <div className="studio-error-banner" role="alert">{error || variantStatus.message}</div>
    )}
    {hasPlayer
      ? <MeasurementPlayer key={displayTake.name} take={displayTake} data={data} viewerWidth={viewerWidth} onResize={setViewerWidth}/>
      : !error && <div className="motion-empty"><Focus/><h2>{loading || (take && !data) ? "측정 기록을 읽는 중…" :
        take ? "이 촬영에 저장된 프레임이 없습니다" : "분석할 촬영이 없습니다"}</h2>
        {!loading && (!take || data) && <><p>실시간 촬영에서 물체 추적을 시작하고 영상·자세를 녹화하세요.</p>
          <button onClick={onCapture}><Camera/>실시간 촬영 열기</button></>}</div>}
  </div></div>;
}
