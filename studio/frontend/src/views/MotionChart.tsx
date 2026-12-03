import React, { useEffect, useId, useMemo, useRef, useState } from "react";

export type XYZ = [number, number, number];
export type Quaternion = [number, number, number, number];
export type ChartPoint = { t: number; delta: XYZ | null; rotation?: XYZ | null; heading?: number | null;
  quaternion?: Quaternion | null; take_delta?: XYZ | null; extrinsic?: XYZ | null; intrinsic?: XYZ | null;
  segment?: XYZ | null; segment_id?: number | null };
export type Quantity = "take_delta" | "quaternion";
export type AxisRange = { min: number; max: number };
export const axes = ["X", "Y", "Z"] as const;
export const opticalIndexForFrd = [2, 0, 1] as const;
export function frdVector(optical: readonly number[] | null | undefined): XYZ | null {
  return optical ? opticalIndexForFrd.map(i => optical[i]) as XYZ : null;
}
export const colors = ["var(--axis-x)", "var(--axis-y)", "var(--axis-z)"];
export const plots = [
  {quantity: "take_delta", title: "시작점 대비 변위 · CAM 01 FRD", unit: "mm"},
  {quantity: "quaternion", title: "시작 자세 대비 쿼터니언 · CAM 01 FRD", unit: ""},
] as const;
const seriesLabels = {take_delta: ["X 전방","Y 오른쪽","Z 아래"], quaternion: ["w","x","y","z"]};
export const quaternionColors = ["#d5ac63",...colors];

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

function automaticAxis(samples: (number[] | null)[]) {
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
    const axis = fixedAxis ? { ...fixedAxis, ticks: [fixedAxis.min, 0, fixedAxis.max] } : automaticAxis(samples);
    const y = (v: number) => bottom - (bottom - top) * (v - axis.min) / (axis.max - axis.min);
    const ticks = axis.ticks.map(value => ({value, y: y(value)}));
    const last = samples.at(-1);
    const overflow = fixedAxis && last ? last.flatMap((v,i) =>
      v < axis.min || v > axis.max ? [{i, value: v, above: v > axis.max}] : []) : [];
    const singles: { x: number; y: number; axis: number }[] = [];
    const paths = seriesLabels[quantity].map((_, axis) => rows.map((row, i) => {
      const values = samples[i];
      if (!values) return "";
      const adjacent = (j: number) => {
        const other = rows[j], neighbor = samples[j];
        if (!neighbor || Math.abs(other.t-row.t) > .35) return false;
        return true;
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
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={plots.find(plot => plot.quantity === quantity)?.title}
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
      {overflow.map(({i, value, above}) => <path key={i} transform={`translate(${right-i*9},${above ? top : bottom})`}
        d={above ? "M0,-4 l-4,8 h8z" : "M0,4 l-4,-8 h8z"} fill={palette[i]}><title>{`표시 범위 초과 · ${value.toFixed(1)}`}</title></path>)}
      {cursor != null && <line className="motion-cursor" x1={x(cursor)} x2={x(cursor)} y1={top} y2={bottom}/>}
    </svg>
  </div>;
}

export function AxisLegend({quantity = "take_delta"}: {quantity?: Quantity}) {
  const palette = quantity === "quaternion" ? quaternionColors : colors;
  return <div className="axis-legend">{seriesLabels[quantity].map((axis, i) =>
    <span key={axis}><i style={{ background: palette[i] }} />{axis}</span>)}</div>;
}
