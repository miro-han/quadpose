import React, { useEffect, useId, useMemo, useRef, useState } from "react";

export type XYZ = [number, number, number];
export type Quaternion = [number, number, number, number];
export type RotationPoint = { accumulated?: XYZ | null; euler?: XYZ | null; geodesic?: [number] | null;
  quaternion?: readonly number[] | null; rotation_segment?: number; travel_deg?: number;
  euler_singular?: boolean; rotation_break?: "missing" | "time" | "step" | null };
export type ChartPoint = RotationPoint & { t: number; delta: XYZ | null; rotation?: XYZ | null; heading?: number | null;
  take_delta?: XYZ | null; extrinsic?: XYZ | null; intrinsic?: XYZ | null;
  segment?: XYZ | null; segment_id?: number | null };
export type RotationMode = "accumulated" | "euler" | "geodesic" | "quaternion";
export type Quantity = "take_delta" | RotationMode;
export type AxisRange = { min: number; max: number };
export const axes = ["X", "Y", "Z"] as const;
export const opticalIndexForFrd = [2, 0, 1] as const;
export function frdVector(optical: readonly number[] | null | undefined): XYZ | null {
  return optical ? opticalIndexForFrd.map(i => optical[i]) as XYZ : null;
}
export const colors = ["var(--axis-x)", "var(--axis-y)", "var(--axis-z)"];
const frdAxes = ["X 전방", "Y 오른쪽", "Z 아래"];
export const displacementPlot = {title: "시작점 대비 변위", labels: frdAxes, unit: "mm"};
export const rotationPlots = {
  accumulated: {title: "누적 축별 회전량", labels: frdAxes, unit: "°",
    description: "고정축 회전 증분의 합입니다. 이력이 끊기면 새 구간에서 0°부터 시작합니다."},
  euler: {title: "연속 Euler 각", labels: ["Roll", "Pitch", "Yaw"], unit: "°",
    description: "촬영 시작 자세 기준 · 고정 XYZ (Rz Ry Rx). 특이점에서는 Roll과 Yaw를 독립적으로 결정할 수 없습니다."},
  geodesic: {title: "상대 회전각", labels: ["최단각"], unit: "°",
    description: "촬영 시작 자세와의 최단 회전각입니다. 범위는 0–180°이며 운동 이력과 무관합니다."},
  quaternion: {title: "Quaternion · 고급", labels: ["w", "x", "y", "z"], unit: "",
    description: "촬영 시작 자세 기준 상대 Quaternion입니다."},
} satisfies Record<RotationMode, typeof displacementPlot & {description: string}>;
const plots = {take_delta: displacementPlot, ...rotationPlots};
const breakLabels = {missing: "회전 미측정", time: "측정 시각 불연속", step: "큰 자세 변화 · 회전 방향 불확실"};
export const quaternionColors = ["#d5ac63",...colors];

export function RotationModeSelect({value, onChange}: { value: RotationMode; onChange: (value: RotationMode) => void }) {
  return <select aria-label="회전 표시 모드" value={value} onChange={e => onChange(e.target.value as RotationMode)}>
    {Object.entries(rotationPlots).map(([mode, {title}]) => <option key={mode} value={mode}>{title}</option>)}
  </select>;
}

export function RotationReading({sample, mode}: {sample?: RotationPoint | null; mode: RotationMode}) {
  const {labels, unit} = rotationPlots[mode];
  const values = sample?.[mode];
  return <>
    <div className="rotation-values" aria-label="선택 시점 회전값">
      {labels.map((label, i) => <span key={label}>{label} <b>{values ? values[i].toFixed(mode === "quaternion" ? 3 : 1) + unit : "—"}</b></span>)}
    </div>
    <small>{sample?.rotation_segment === undefined ? (values ? "회전 미측정 · 저장된 자세" : "회전 미측정") :
      `회전 구간 ${sample.rotation_segment} · 구간 총 회전 이동량 ${sample.travel_deg?.toFixed(1)}°`}
      {sample?.rotation_break && ` · 이력 단절 (${breakLabels[sample.rotation_break]})`}
      {mode === "euler" && sample?.euler_singular && " · Euler 특이점"}
    </small>
  </>;
}

export function segmentQuaternion(optical?: readonly number[] | null): Quaternion | null {
  const v=frdVector(optical);
  if (!v) return null;
  const degrees=Math.hypot(...v), half=degrees*Math.PI/360;
  const scale=degrees ? Math.sin(half)/degrees : 0;
  return [Math.cos(half),v[0]*scale,v[1]*scale,v[2]*scale];
}

export function timeLabel(t: number) {
  const ms = Math.round(Math.max(0, t) * 1000);
  return Math.floor(ms / 60000) + ":" + String(Math.floor(ms / 1000) % 60).padStart(2, "0")
    + "." + String(ms % 1000).padStart(3, "0");
}

function automaticAxis(samples: (readonly number[] | null)[]) {
  let lo = 0, hi = 0;
  for (const sample of samples) for (const v of sample ?? []) {
    lo = Math.min(lo, v); hi = Math.max(hi, v);
  }
  const span = Math.max(1, hi-lo);
  const quantum = 10 ** Math.floor(Math.log10(span/3));
  const step = [1, 2, 5, 10].map(n => n*quantum).find(n => n >= span/3)!;
  lo = Math.floor(lo/step)*step; hi = Math.ceil(hi/step)*step;
  if (lo === hi) { lo -= step; hi += step; }
  return { min: lo, max: hi, ticks: Array.from({length: Math.round((hi-lo)/step)+1}, (_,i) => +(lo+i*step).toPrecision(5)) };
}

export function MotionChart({ rows, start = 0, end, cursor, onSeek, quantity="take_delta", fixedAxis, showTime = true, fitHeight = false }: {
  rows: ChartPoint[]; start?: number; end: number; cursor?: number; onSeek?: (t: number) => void;
  quantity?: Quantity; fixedAxis?: AxisRange; showTime?: boolean; fitHeight?: boolean;
}) {
  const plot = useRef<HTMLDivElement>(null);
  const clipId = useId();
  const [size, setSize] = useState({width: 800, height: 138});
  useEffect(() => {
    if (!plot.current) return;
    const observer = new ResizeObserver(([{contentRect}]) => {
      const width = Math.max(160, contentRect.width), height = fitHeight ? Math.max(52, contentRect.height) : 138;
      setSize(old => old.width === width && old.height === height ? old : {width, height});
    });
    observer.observe(plot.current);
    return () => observer.disconnect();
  }, [fitHeight]);
  const width = size.width, footer = showTime ? 26 : 10;
  const height = fitHeight ? size.height : (fixedAxis ? 59 : 110) + footer;
  const left = 42, right = width - 12, top = 8, bottom = height - footer;
  const samples = useMemo(() => rows.map(row => row[quantity] ?? null), [rows, quantity]);
  const palette = quantity === "quaternion" ? quaternionColors : colors;
  const x = (t: number) => left + (right - left) * (t - start) / (end - start || 1);
  const { paths, singles, ticks, overflow } = useMemo(() => {
    const axis = fixedAxis ? { ...fixedAxis, ticks: [fixedAxis.min, 0, fixedAxis.max] }
      : quantity === "geodesic" ? {min: 0, max: 180, ticks: [0, 90, 180]} : automaticAxis(samples);
    const y = (v: number) => bottom - (bottom - top) * (v - axis.min) / (axis.max - axis.min);
    const ticks = axis.ticks.map(value => ({value, y: y(value)}));
    const last = samples.at(-1);
    const overflow = fixedAxis && last ? last.flatMap((v,i) =>
      v < axis.min || v > axis.max ? [{i, value: v, above: v > axis.max}] : []) : [];
    const singles: { x: number; y: number; axis: number }[] = [];
    const points = rows.flatMap((row, index) => {
      const values = samples[index];
      return values ? [{row, values, index}] : [];
    });
    const paths = plots[quantity].labels.map((_, axis) => points.map(({row, values, index}, i) => {
      const adjacent = (j: number) => {
        const neighbor = points[j];
        if (!neighbor) return false;
        const gap = Math.abs(neighbor.row.t - row.t);
        if (quantity === "take_delta") return Math.abs(neighbor.index - index) === 1 && gap <= .35;
        return row.rotation_segment !== undefined && row.rotation_segment === neighbor.row.rotation_segment && gap <= .65;
      };
      const connected = adjacent(i-1);
      if (!connected && !adjacent(i+1)) {
        singles.push({ x: x(row.t), y: y(values[axis]), axis });
      }
      return (connected ? "L" : "M") + x(row.t).toFixed(2) + " " + y(values[axis]).toFixed(2);
    }).join(""));
    return { paths, singles, ticks, overflow };
  }, [rows, samples, start, end, width, quantity, fixedAxis, bottom]);
  const traces = useMemo(() => <g clipPath={`url(#${clipId})`}>
    {paths.map((d, i) => <path key={i} d={d} stroke={palette[i]} fill="none" strokeWidth="2" />)}
    {singles.map((p, i) => <circle key={i} cx={p.x} cy={p.y} r="2" fill={palette[p.axis]} />)}
  </g>, [paths, singles, palette, clipId]);
  return <div className="motion-chart" ref={plot}>
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={plots[quantity].title}
      style={{ cursor: onSeek ? "crosshair" : undefined }}
      onClick={onSeek ? e => {
        const point = e.currentTarget.createSVGPoint();
        point.x = e.clientX; point.y = e.clientY;
        const matrix = e.currentTarget.getScreenCTM();
        if (matrix) onSeek(start + Math.min(1, Math.max(0,
          (point.matrixTransform(matrix.inverse()).x - left) / (right - left))) * (end - start));
      } : undefined}>
      {ticks.map(tick => <g key={tick.value}><line x1={left} x2={right} y1={tick.y} y2={tick.y} />
        <text x={left - 8} y={tick.y + 4} textAnchor="end">{tick.value}</text></g>)}
      {showTime && (width < 430 ? [0, .5, 1] : [0, .25, .5, .75, 1]).map(n => <text key={n} x={left + (right - left) * n} y={height-7}
        textAnchor={n === 1 ? "end" : n === 0 ? "start" : "middle"}>{(start + (end - start) * n).toFixed(1)} s</text>)}
      <defs><clipPath id={clipId}><rect x={left-1} y={top-1} width={right-left+2} height={bottom-top+2}/></clipPath></defs>
      {traces}
      {quantity !== "take_delta" && <g clipPath={`url(#${clipId})`}>{rows.map((row, i) => row.rotation_break &&
        <line key={i} className="rotation-break" x1={x(row.t)} x2={x(row.t)} y1={top} y2={bottom} strokeDasharray="3 3">
          <title>{breakLabels[row.rotation_break]}</title>
        </line>)}</g>}
      {overflow.map(({i, value, above}) => <path key={i} transform={`translate(${right-i*9},${above ? top : bottom})`}
        d={above ? "M0,-4 l-4,8 h8z" : "M0,4 l-4,-8 h8z"} fill={palette[i]}><title>{`표시 범위 초과 · ${value.toFixed(1)}`}</title></path>)}
      {cursor != null && <line className="motion-cursor" x1={x(cursor)} x2={x(cursor)} y1={top} y2={bottom}/>}
    </svg>
  </div>;
}

export function AxisLegend({quantity = "take_delta"}: {quantity?: Quantity}) {
  const palette = quantity === "quaternion" ? quaternionColors : colors;
  return <div className="axis-legend">{plots[quantity].labels.map((axis, i) =>
    <span key={axis}><i style={{ background: palette[i] }} />{axis}</span>)}</div>;
}
