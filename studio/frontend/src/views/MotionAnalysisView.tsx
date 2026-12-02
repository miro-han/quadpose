import React, { useEffect, useRef, useState } from "react";
import { Activity, ArrowUpRight, Camera, Check, ChevronLeft, ChevronRight, Copy, Download,
  Film, Focus, Pause, Play, RefreshCw, Video } from "lucide-react";
import { API_BASE, rpc } from "../api";
import { axes, AxisLegend, ChartPoint, colors, MotionChart, timeLabel, XYZ } from "./MotionChart";

type Take = { id: string; name: string; variant: string; created_at: string; duration: number };
type Sample = ChartPoint & { frame1: number | null; frame2: number | null; center: XYZ | null };
type Replay = { phase: "ready" | "missing" | "building" | "error" | "unavailable"; message?: string };
type Data = { rows: Sample[]; cameras: boolean[]; replay: Replay };
const errorText = (err: unknown) => err instanceof Error ? err.message : String(err);
// tools.motion_replay exports at 24 Hz and renders the last frame at the take's end.
const replayFps = 24;
const takeLabel = (take: Take) => (take.created_at ? take.created_at.slice(0, 19).replace("T", " ") : take.name)
  + (take.variant ? " · " + take.variant : "");

function sampleIndex(rows: Sample[], t: number) {
  let lo = 0, hi = rows.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (rows[mid].t <= t + 1e-7) lo = mid + 1; else hi = mid;
  }
  return lo - 1;
}

function SourceFrame({ url, slot, index }: { url: string; slot: number; index: number | null }) {
  const [failed, setFailed] = useState("");
  const src = url + "/frame/" + slot + "/" + index + ".jpg";
  return <figure className="source-frame">
    {index !== null && failed !== src
      ? <img key={src} src={src} onError={() => setFailed(src)} alt={`카메라 ${slot} 원본 프레임 ${index}`}/>
      : <span>원본 프레임 없음</span>}
    <figcaption>CAM 0{slot}<b>{index == null ? "—" : "#" + index}</b></figcaption>
  </figure>;
}

function MeasurementPlayer({ take, data }: { take: Take; data: Data }) {
  const { rows } = data;
  const [replay, setReplay] = useState(data.replay);
  const [mode, setMode] = useState<"replay" | "raw">(data.replay.phase === "ready" ? "replay" : "raw");
  const [t, setTime] = useState(rows[0]?.t ?? 0);
  const [playing, setPlaying] = useState(false);
  const [basis, setBasis] = useState<"delta" | "center">("delta");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [requesting, setRequesting] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const current = useRef(t);
  const end = Math.max(take.duration, rows.at(-1)?.t ?? 0);
  const url = API_BASE + "/api/motion/" + take.id;
  const index = sampleIndex(rows, t);
  const row = rows[index] && t - rows[index].t <= .35 ? rows[index] : undefined;
  const xyz = row?.[basis];
  const hasCenter = React.useMemo(() => rows.some(row => row.center !== null), [rows]);
  const valid = React.useMemo(() => rows.filter(row => row.delta !== null).length, [rows]);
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
    if (!xyz || !row) return;
    const prefix = basis === "center" ? "center" : "delta";
    const header = ["time_s", "camera1_frame", "camera2_frame", ...axes.map(a => prefix + "_" + a.toLowerCase() + "_mm")];
    try {
      await navigator.clipboard.writeText(header.join("\t") + "\n"
        + [row.t, row.frame1, row.frame2, ...xyz].join("\t"));
      setNotice("열 이름과 좌표를 복사했습니다.");
    } catch { setError("클립보드에 접근할 수 없습니다. 전체 CSV에서 선택한 프레임을 확인하세요."); }
  }
  const rawFrames = <div className="source-pair">{[row?.frame1, row?.frame2].map((frame, i) =>
    <SourceFrame key={i} url={url} slot={i + 1} index={data.cameras[i] ? frame ?? null : null} />)}</div>;
  return <>
    <div className="analysis-grid">
      <section className="motion-card video-card">
        <header className="motion-head"><h2><Film/>영상 모니터</h2>
          <div className="motion-switch" aria-label="영상 선택">
            <button aria-pressed={mode === "raw"} onClick={() => { stop(); setMode("raw"); }}>원본 2뷰</button>
            <button aria-pressed={mode === "replay"} disabled={replay.phase !== "ready"}
              onClick={() => { stop(); setMode("replay"); }}>분석 영상</button>
          </div></header>
        {mode === "replay" ? <video ref={video} className="replay-screen" playsInline preload="auto"
          aria-label="두 카메라와 측정 그래프를 합성한 분석 영상" src={url + "/motion_replay.mp4"}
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
        <div className="media-footer">
          {replay.phase === "ready" ? <a href={url + "/motion_replay.mp4"} download={take.name + ".mp4"}><Download/>분석 MP4 저장</a>
            : replay.phase === "unavailable" ? <span>분석 영상 생성에 필요한 원본 파일이 없습니다.</span>
            : <button disabled={requesting || replay.phase === "building"} onClick={() => void build()}><Film/>
              {replay.phase === "building" ? "분석 영상 생성 중…" : replay.phase === "error" ? "MP4 생성 다시 시도" : "분석 MP4 만들기"}</button>}
          <span>카메라 1 수신 시각 기준</span>
        </div>
      </section>
      <section className="motion-card readout-card">
        <header className="motion-head"><h2><Focus/>선택 시점 좌표</h2><span className={"measure-state " + (xyz ? "valid" : "")}>
          {xyz ? "측정됨" : "미측정"}</span></header>
        <div className="coordinate-body">
          <label className="basis-select">좌표 기준<select aria-label="좌표 기준" value={basis}
            onChange={e => { setBasis(e.target.value as typeof basis); setNotice(""); }}>
            <option value="delta">추적 시작점 대비 변위</option>
            <option value="center" disabled={!hasCenter}>카메라 1 기준 중심 위치{!hasCenter ? " · 기록 없음" : ""}</option>
          </select></label>
          <div className="axis-values">{axes.map((axis, i) => <div key={axis}>
            <b style={{ color: colors[i] }}>{basis === "delta" ? "Δ" : ""}{axis}</b>
            <strong>{xyz ? xyz[i].toFixed(2) : "—"}</strong><small>mm</small></div>)}</div>
          <p className="coordinate-note">카메라 1에서 본 오른쪽이 +X, 아래가 +Y, 렌즈에서 멀어지는 방향이 +Z입니다.</p>
          <div className="sample-stamp"><span>측정 시각</span><b>{row ? timeLabel(row.t) : "—"}</b></div>
          <div className="sample-stamp"><span>CAM 01 / 02 프레임</span><b>{row?.frame1 ?? "—"} / {row?.frame2 ?? "—"}</b></div>
          <button className="coordinate-copy" disabled={!xyz} onClick={() => void copy()}><Copy/>선택 좌표 복사</button>
          {notice && <small role="status"><Check size={13}/> {notice}</small>}
          {mode === "replay" && <div className="source-inspect"><h3>같은 시점의 원본</h3>{rawFrames}</div>}
        </div>
      </section>
      <section className="motion-card chart-card">
        <header className="motion-head"><h2><Activity/>변위 그래프 <small>mm</small></h2><AxisLegend/></header>
        <MotionChart rows={rows} end={end} cursor={t} onSeek={value => {
          const i = sampleIndex(rows, value);
          const nearest = i < 0 ? rows[0] : rows[i + 1] && rows[i + 1].t - value < value - rows[i].t ? rows[i + 1] : rows[i];
          if (nearest && Math.abs(nearest.t - value) <= .35) seek(nearest.t); else seek(value);
        }}/>
        <footer className="chart-footer"><span>그래프를 눌러 해당 시점의 영상과 좌표를 확인하세요.</span>
          <b>측정 {valid} / {rows.length} 프레임</b></footer>
      </section>
    </div>
    {(error || replay.message) && <div role="alert" className="studio-error-banner">{error || replay.message}</div>}
  </>;
}

export function MotionAnalysisView({ initialFolder, onCapture }: { initialFolder: string; onCapture: () => void }) {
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
  return <main className="motion-workspace"><div className="motion-content">
    <header className="analysis-title"><div><h1>모션 분석</h1>
      <p>두 카메라의 영상과 3차원 위치를 같은 시간축에서 확인합니다.</p></div>
      <button className="capture-link" onClick={onCapture}><Camera/>실시간 촬영<ArrowUpRight/></button></header>
    <div className="take-toolbar"><label><Video/><span>촬영 세션</span>
      <select aria-label="촬영 세션" disabled={!takes.length} value={selected}
        onChange={e => { setData(null); setError(""); setSelected(e.target.value); }}>
        {!takes.length && <option value="">선택 가능한 촬영 없음</option>}
        {takes.map(item => <option key={item.id} value={item.id}>{takeLabel(item)}</option>)}</select></label>
      <button aria-label="촬영 목록 새로고침" onClick={() => setRevision(n => n + 1)}><RefreshCw/></button>
      {take && <a className="csv-link" download href={API_BASE + "/api/motion/" + take.id + "/motion_pose.csv"}><Download/>전체 좌표 CSV</a>}
    </div>
    {error && <div className="studio-error-banner" role="alert">{error}</div>}
    {take && data?.rows.length ? <MeasurementPlayer key={take.id} take={take} data={data}/>
      : !error && <div className="motion-empty"><Focus/><h2>{loading || (take && !data) ? "측정 기록을 읽는 중…" :
        take ? "이 촬영에 저장된 프레임이 없습니다" : "분석할 촬영이 없습니다"}</h2>
        {!loading && (!take || data) && <><p>실시간 촬영에서 상자 추적을 시작하고 영상·자세를 녹화하세요.</p>
          <button onClick={onCapture}><Camera/>실시간 촬영 열기</button></>}</div>}
  </div></main>;
}
