import React, { useEffect, useRef, useState } from "react";
import { Camera, Check, ChevronLeft, ChevronRight, Copy, Download,
  Film, Focus, Pause, Play, RefreshCw } from "lucide-react";
import { API_BASE, rpc } from "../api";
import { MaterialSurface } from "../ui";
import { axes, AxisLegend, ChartPoint, colors, MotionChart, timeLabel, XYZ } from "./MotionChart";
import { noCameras, noSlots, PoseScene, recentSceneSample, recordedOrientation, type SceneCamera, type SceneReference } from "./PoseScene";

type Take = { id: string; name: string; variant: string; created_at: string; duration: number };
type Sample = ChartPoint & { frame1: number | null; frame2: number | null; frame3?: number | null; center: XYZ | null; used_slots?: number[] | null;
  measured_rpy?: XYZ | null; source?: "primary" | "assist" | "position_only" | null; output_age_ms?: number | null };
type Replay = { phase: "ready" | "missing" | "building" | "error" | "unavailable"; message?: string };
type Data = { rows: Sample[]; cameras: boolean[]; camera_times?: (number[] | null)[]; rotation_frame_slot?: number | null;
  scene_reference?: SceneReference | null; scene_cameras?: SceneCamera[]; tracking_origin_mm?: XYZ | null; replay: Replay };
const errorText = (err: unknown) => err instanceof Error ? err.message : String(err);
// tools.motion_replay exports at 24 Hz and renders the last frame at the take's end.
const replayFps = 24;
const readoutHz = 5;
const defaultViewerWidth = 49;
const quaternionAxis = { min: -1, max: 1 };
const takeLabel = (take: Take) => (take.created_at ? take.created_at.slice(0, 19).replace("T", " ") : take.name)
  + (take.variant ? " · " + take.variant : "");

function sampleIndex(rows: Sample[] | number[], t: number) {
  let lo = 0, hi = rows.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    const item = rows[mid];
    if ((typeof item === "number" ? item : item.t) <= t + 1e-7) lo = mid + 1; else hi = mid;
  }
  return lo - 1;
}

function recentReading(rows: Sample[], index: number, t: number, field: "center" | "delta" | "rotation" | "heading" | "segment") {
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

function ResultCharts({rows, rotationBasis, end, t, onSeek}: {
  rows: Sample[]; rotationBasis: string; end: number; t: number; onSeek: (time: number) => void;
}) {
  const [representation, setRepresentation] = useState<"quaternion" | "segment">("quaternion");
  const measured = React.useMemo(() => ({
    heading: rows.some(r => r.heading != null),
    rotation: rows.some(r => r.rotation != null),
    delta: rows.filter(r => r.delta != null).length,
    segment: rows.some(r => r.segment != null),
  }), [rows]);
  const plots = [
    {key: "heading", title: "책상 위 회전", unit: "°"},
    {key: "rotation", title: rotationBasis + " 회전", unit: "°"},
    {key: "delta", title: "시작점 대비 변위", unit: "mm"},
    {key: "segment", title: "구간 회전", unit: ""},
  ] as const;
  return <MaterialSurface as="section" opticalEffects={false} className="motion-card chart-card" aria-label="촬영 그래프">
    <header className="motion-head"><h2>촬영 그래프</h2><small>측정 {measured.delta} / {rows.length} 프레임</small></header>
    {plots.map(({key, title, unit}) => {
      const quantity = key === "segment" ? representation : key;
      return <section className="result-plot" key={key} aria-label={title}>
        <header><h3>{title} {unit && <small>{unit}</small>}</h3>
          {key === "segment" && <select aria-label="구간 회전 표현" value={representation}
            onChange={e => setRepresentation(e.target.value as typeof representation)}>
            <option value="quaternion">쿼터니언</option><option value="segment">회전벡터 · °</option>
          </select>}
          {key !== "heading" && <AxisLegend quantity={quantity}/>}</header>
        <div className="plot-area"><MotionChart rows={rows} quantity={quantity} end={end} cursor={t} onSeek={onSeek}
          fixedAxis={quantity === "quaternion" ? quaternionAxis : undefined} showTime={key === "segment"} fitHeight/>
          {!measured[key] && <span className="plot-empty">이 촬영에 {title} 기록 없음</span>}</div>
      </section>;
    })}
    <footer className="chart-footer">그래프를 누르면 해당 시점으로 이동합니다.</footer>
  </MaterialSurface>;
}

function MeasurementPlayer({ take, data, viewerWidth, onResize }: {
  take: Take; data: Data; viewerWidth: number; onResize: (value: number) => void;
}) {
  const [rows, setRows] = useState(data.rows);
  const [segmentBusy, setSegmentBusy] = useState(false);
  const hasSegment = React.useMemo(() => data.rotation_frame_slot === 1 && data.rows.some(r => r.segment != null), [data]);
  const [replay, setReplay] = useState(data.replay);
  const positions = React.useMemo(() => data.rows.filter(r => r.delta || r.center), [data.rows]);
  const poses = React.useMemo(() => positions.filter(r => r.measured_rpy), [positions]);
  const firstPosition = positions[0], firstPose = poses[0];
  const hasSlots = React.useMemo(() => data.rows.some(r => r.used_slots != null), [data.rows]);
  const hasSource = React.useMemo(() => data.rows.some(r => r.source != null), [data.rows]);
  const hasScene = firstPosition != null || !!data.scene_cameras?.length;
  const [mode, setMode] = useState<"pose" | "replay" | "raw">(hasScene ? "pose"
    : !data.cameras.some(Boolean) && data.replay.phase === "ready" ? "replay" : "raw");
  const [details, setDetails] = useState(false);
  const [t, setTime] = useState(firstPose?.t ?? firstPosition?.t ?? rows[0]?.t ?? 0);
  const [playing, setPlaying] = useState(false);
  const [basis, setBasis] = useState<"delta" | "center">(() => rows.some(r => r.center != null) ? "center" : "delta");
  const rotationBasis = data.rotation_frame_slot === 1 ? "CAM 01 고정축" : "초기 상자 축";
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [requesting, setRequesting] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const current = useRef(t);
  const playbackStart = useRef(t);
  const end = Math.max(take.duration, rows.at(-1)?.t ?? 0);
  const url = API_BASE + "/api/motion/" + take.id;
  const index = sampleIndex(rows, t);
  const row = rows[index] && t - rows[index].t <= .35 ? rows[index] : undefined;
  // Look up each component on the playhead clock so reverse seeks never inherit a future pose.
  const position = recentSceneSample(positions[sampleIndex(positions, t)], t);
  const pose = recentSceneSample(poses[sampleIndex(poses, t)], t);
  const rotation = React.useMemo(() => recordedOrientation(pose?.measured_rpy ?? null, data.scene_reference),
    [pose, data.scene_reference]);
  const readoutTime = playing
    ? playbackStart.current + Math.floor(Math.max(0, t - playbackStart.current) * readoutHz) / readoutHz : t;
  const readoutIndex = playing ? sampleIndex(rows, readoutTime) : index;
  const readoutRow = recentSceneSample(rows[readoutIndex], readoutTime);
  const coords = recentReading(rows, readoutIndex, readoutTime, basis);
  const heading = recentReading(rows, readoutIndex, readoutTime, "heading");
  const angles = recentReading(rows, readoutIndex, readoutTime, "rotation");
  const segment = hasSegment ? recentReading(rows, readoutIndex, readoutTime, "segment") : undefined;
  const xyz = coords?.[basis];
  const metadata = coords ?? readoutRow;
  const readoutFrames = framesOf(metadata, data.cameras.length);
  const hasCenter = React.useMemo(() => rows.some(row => row.center !== null), [rows]);
  async function startSegment() {
    if (!readoutRow?.rotation || segmentBusy) return;
    seek(readoutRow.t); setSegmentBusy(true); setError("");
    try {
      const updated = await rpc<Data>("motion.samples", { id: take.id, segment_start: readoutRow.t });
      setRows(updated.rows);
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
  function seek(value: number) {
    stop(); setNotice("");
    const next = Math.min(end, Math.max(0, value));
    update(next);
    alignReplay(next);
  }
  function jumpSample(step: number) {
    const target = step < 0 && index >= 0 && t > rows[index].t + .001 ? index : index + step;
    if (rows[target]) seek(rows[target].t);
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
    const prefix = basis === "center" ? "center" : "delta";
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
            center={position?.center ?? null} trackingOrigin={data.tracking_origin_mm ?? null}
            cameras={data.scene_cameras ?? noCameras} usedSlots={row?.used_slots ?? (hasSlots ? noSlots : null)} archived
            heldPosition={!!position && !(row?.delta || row?.center)} heldRotation={!!pose && !row?.measured_rpy}
            normalized={!!firstPose && !data.scene_reference}
            positionOnlyArchive={!firstPose} trail={data.rows} until={rows[index]?.t ?? -Infinity}/>
            : mode === "replay" ? <video ref={video} className="replay-screen" playsInline preload="auto"
            aria-label="카메라 영상과 자세 그래프를 합성한 분석 영상" src={url + "/motion_replay.mp4"}
            onLoadedMetadata={() => alignReplay(current.current)}
            onEnded={() => { setPlaying(false); update(end); }}
            onError={() => { stop(); setMode("raw"); setError("분석 영상 재생에 실패했습니다. 원본 프레임을 표시합니다."); }}/>
            : <div className="raw-screen">{rawFrames}</div>}
          <div className="transport">
            <button className="play-button" aria-label={playing ? "일시 정지" : "재생"} onClick={() => void togglePlay()}>
              {playing ? <Pause/> : <Play/>}</button>
            <button aria-label="이전 프레임" disabled={index < 0 || (index === 0 && t <= rows[0].t + .001)}
              onClick={() => jumpSample(-1)}><ChevronLeft/></button>
            <button aria-label="다음 프레임" disabled={index >= rows.length - 1} onClick={() => jumpSample(1)}><ChevronRight/></button>
            <input type="range" aria-label="재생 시점" aria-valuetext={timeLabel(t)} min={0} max={end} step=".001"
              value={t} onChange={e => seek(+e.target.value)}/>
            <time>{timeLabel(t)} <small>/ {timeLabel(end)}</small></time>
          </div>
        </MaterialSurface>
        <MaterialSurface as="aside" opticalEffects={false} className="motion-card readout-card">
          <header className="motion-head"><h2><Focus/>선택 시점 좌표</h2><span className={"measure-state " + (xyz ? "valid" : "")}>
            {coords ? coords === readoutRow ? "측정됨" : "직전 좌표" : "미측정"}</span>
            <select aria-label="좌표 기준" value={basis}
              onChange={e => { setBasis(e.target.value as typeof basis); setNotice(""); }}>
              <option value="delta">추적 시작점 대비 변위</option>
              <option value="center" disabled={!hasCenter}>카메라 1 기준 중심 위치{!hasCenter ? " · 기록 없음" : ""}</option>
            </select></header>
          <div className="coordinate-body">
            <div className="axis-values">{axes.map((axis, i) => <div key={axis}>
              <b style={{ color: colors[i] }}>{basis === "delta" ? "Δ" : ""}{axis}</b>
              <strong>{xyz ? xyz[i].toFixed(2) : "—"}</strong><small>mm</small></div>)}</div>
            <div className="readout-meta">
              <div className="sample-stamp"><span>좌표 측정 시각</span><b>{coords ? timeLabel(coords.t) : "—"}</b></div>
              <div className="sample-stamp"><span>책상 위 회전<HeldLabel held={!!heading && heading !== readoutRow}/></span><b>{heading ? heading.heading.toFixed(1)+"°" : "—"}</b></div>
              {hasSegment && <div className="sample-stamp angle-reading"><span>구간 회전벡터 · CAM 01 X/Y/Z<HeldLabel held={!!segment && segment !== readoutRow}/></span>
                <b>{segment?.segment?.map(v => v.toFixed(1)+"°").join(" / ") ?? "—"}</b></div>}
            </div>
            <details className="result-details" onToggle={e => setDetails(e.currentTarget.open)}>
              <summary>측정 상세</summary>
              <p className="coordinate-note">CAM 01 기준으로 +X는 오른쪽, +Y는 아래, +Z는 카메라에서 멀어지는 방향입니다.</p>
              {hasSource && <div className="sample-stamp"><span>측정 방식</span><b>{metadata?.source ? { primary: "기본 추정", assist: "보조 융합", position_only: "위치만" }[metadata.source] : "—"}
                {metadata?.output_age_ms != null && ` · 출력까지 ${metadata.output_age_ms.toFixed(0)} ms`}</b></div>}
              {hasSlots && <div className="sample-stamp"><span>측정 카메라</span><b>{metadata?.used_slots?.length ? "CAM "+metadata.used_slots.map(s => String(s).padStart(2,"0")).join(" · ") : "—"}</b></div>}
              <div className="sample-stamp"><span>카메라별 프레임</span><b>{readoutFrames.map(f => f ?? "—").join(" / ")}</b></div>
              <div className="sample-stamp angle-reading"><span>롤 / 피치 / 요 · {rotationBasis}<HeldLabel held={!!angles && angles !== readoutRow}/></span><b>{angles?.rotation?.map(a => a.toFixed(1)+"°").join(" / ") ?? "—"}</b></div>
              {details && mode === "replay" && <div className="source-inspect"><h3>같은 시점의 원본</h3>{rawFrames}</div>}
            </details>
            <div className="result-exports">
              {hasSegment && <button disabled={segmentBusy || !readoutRow?.rotation} onClick={() => void startSegment()}>이 시점에서 구간 시작</button>}
              <button disabled={!xyz} onClick={() => void copy()}><Copy/>표시 좌표 복사</button>
              <a download href={url + "/motion_pose.csv"}><Download/>전체 좌표 CSV</a>
              {replay.phase === "ready" ? <a href={url + "/motion_replay.mp4"} download={take.name + ".mp4"}><Download/>분석 MP4 저장</a>
                : replay.phase === "unavailable" ? <small>분석 영상 생성에 필요한 원본 파일이 없습니다.</small>
                : <button disabled={requesting || replay.phase === "building"} onClick={() => void build()}><Film/>
                  {replay.phase === "building" ? "분석 영상 생성 중…" : replay.phase === "error" ? "MP4 생성 다시 시도" : "분석 MP4 만들기"}</button>}
            </div>
            {notice && <small role="status"><Check size={13}/> {notice}</small>}
          </div>
        </MaterialSurface>
      </div>
      <ResultDivider width={viewerWidth} onChange={onResize}/>
      <ResultCharts rows={rows} rotationBasis={rotationBasis} end={end} t={t} onSeek={value => {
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
  const [data, setData] = useState<Data | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    let active = true;
    setLoading(true); setError("");
    rpc<Take[]>("motion.list").then(items => {
      if (!active) return;
      setTakes(items);
      setSelected(old => items.find(item => item.id === old)?.id
        ?? items.find(item => item.name === initialFolder && !item.variant)?.id ?? items[0]?.id ?? "");
    }).catch(err => { if (active) setError(errorText(err)); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [revision, initialFolder]);
  useEffect(() => {
    let active = true;
    setData(null);
    if (selected) rpc<Data>("motion.samples", { id: selected }).then(payload => { if (active) setData(payload); })
      .catch(err => { if (active) setError(errorText(err)); });
    return () => { active = false; };
  }, [selected, revision]);
  const take = takes.find(item => item.id === selected);
  const hasPlayer = take && data && (data.rows.length > 0 || data.camera_times?.some(times => times?.length) || !!data.scene_cameras?.length);
  return <div className="motion-workspace result-workspace"><div className="motion-content">
    <header className="result-heading"><h1>촬영 결과</h1>
    <div className="take-toolbar"><label><span>촬영 세션</span>
      <select aria-label="촬영 세션" disabled={!takes.length} value={selected}
        onChange={e => { setData(null); setError(""); setSelected(e.target.value); }}>
        {!takes.length && <option value="">선택 가능한 촬영 없음</option>}
        {takes.map(item => <option key={item.id} value={item.id}>{takeLabel(item)}</option>)}</select></label>
      <button aria-label="촬영 목록 새로고침" onClick={() => setRevision(n => n + 1)}><RefreshCw/></button>
      {take && !hasPlayer && <a className="csv-link" download href={API_BASE + "/api/motion/" + take.id + "/motion_pose.csv"}><Download/>전체 좌표 CSV</a>}
    </div></header>
    {error && <div className="studio-error-banner" role="alert">{error}</div>}
    {hasPlayer
      ? <MeasurementPlayer key={take.id} take={take} data={data} viewerWidth={viewerWidth} onResize={setViewerWidth}/>
      : !error && <div className="motion-empty"><Focus/><h2>{loading || (take && !data) ? "측정 기록을 읽는 중…" :
        take ? "이 촬영에 저장된 프레임이 없습니다" : "분석할 촬영이 없습니다"}</h2>
        {!loading && (!take || data) && <><p>실시간 촬영에서 상자 추적을 시작하고 영상·자세를 녹화하세요.</p>
          <button onClick={onCapture}><Camera/>실시간 촬영 열기</button></>}</div>}
  </div></div>;
}
