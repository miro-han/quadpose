import React, { useEffect, useId, useMemo, useRef, useState } from "react";

export type XYZ = [number, number, number];
export type ChartPoint = { t: number; delta: XYZ | null; rotation?: XYZ | null; heading?: number | null;
  segment?: XYZ | null; segment_id?: number | null };
export type Quantity = "delta" | "rotation" | "heading" | "segment" | "quaternion";
export type AxisRange = { min: number; max: number };
export const axes = ["X", "Y", "Z"] as const;
export const colors = ["var(--axis-x)", "var(--axis-y)", "var(--axis-z)"];
const quaternionColors = ["var(--quat-w)", ...colors];
const seriesLabels = {heading: ["책상 위 회전"], rotation: ["롤", "피치", "요"], delta: axes, segment: axes, quaternion: ["w","x","y","z"]};

function seriesValues(rows: ChartPoint[], quantity: Quantity) {
  if (quantity === "heading") return rows.map(row => row.heading == null ? null : [row.heading]);
  if (quantity !== "quaternion") return rows.map(row => row[quantity] ?? null);

  let previous: number[] | null = null;
  return rows.map((row, i) => {
    if (!row.segment) { previous = null; return null; }
    const degrees = Math.hypot(...row.segment);
    const halfAngle = degrees * Math.PI / 360;
    const scale = degrees ? Math.sin(halfAngle) / degrees : 0;
    let q = [Math.cos(halfAngle), ...row.segment.map(v => v * scale)];
    // q and -q are the same attitude. Keep the closest sign within each continuous segment.
    if (previous && row.segment_id === rows[i-1].segment_id && row.t - rows[i-1].t <= .35 &&
        previous.reduce((dot, v, j) => dot + v * q[j], 0) < 0) q = q.map(v => -v);
    previous = q;
    return q;
  });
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

export function MotionChart({ rows, start = 0, end, cursor, onSeek, quantity="delta", fixedAxis, showTime = true, fitHeight = false }: {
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
  const samples = useMemo(() => seriesValues(rows, quantity), [rows, quantity]);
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
        if ((quantity === "segment" || quantity === "quaternion") && other.segment_id !== row.segment_id) return false;
        if (quantity === "segment" && Math.hypot(...values.map((v,k) => v - neighbor[k])) > 180) return false;
        return quantity === "quaternion" || quantity === "delta" || Math.abs(neighbor[axis]-values[axis]) <= 180;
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
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={{heading: "시간에 따른 책상 위 회전각", rotation: "시간에 따른 롤, 피치, 요 회전 그래프", segment: "구간 시작 이후 CAM 01 회전벡터", quaternion: "구간 시작 이후 CAM 01 단위 쿼터니언", delta: "시간에 따른 X, Y, Z 변위 그래프"}[quantity]}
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

export function AxisLegend({quantity = "delta"}: {quantity?: Quantity}) {
  const palette = quantity === "quaternion" ? quaternionColors : colors;
  return <div className="axis-legend">{seriesLabels[quantity].map((axis, i) =>
    <span key={axis}><i style={{ background: palette[i] }} />{axis}</span>)}</div>;
}
