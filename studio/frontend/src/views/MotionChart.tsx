import React, { useEffect, useMemo, useRef, useState } from "react";

export type XYZ = [number, number, number];
export type ChartPoint = { t: number; delta: XYZ | null; rotation?: XYZ | null; heading?: number | null };
export type Quantity = "delta" | "rotation" | "heading";
const valuesAt = (row: ChartPoint, quantity: Quantity) => quantity === "heading"
  ? (row.heading == null ? null : [row.heading]) : row[quantity];
export const axes = ["X", "Y", "Z"] as const;
export const colors = ["var(--axis-x)", "var(--axis-y)", "var(--axis-z)"];

export function timeLabel(t: number) {
  const ms = Math.round(Math.max(0, t) * 1000);
  return Math.floor(ms / 60000) + ":" + String(Math.floor(ms / 1000) % 60).padStart(2, "0")
    + "." + String(ms % 1000).padStart(3, "0");
}

export function MotionChart({ rows, start = 0, end, cursor, onSeek, quantity="delta" }: {
  rows: ChartPoint[]; start?: number; end: number; cursor?: number; onSeek?: (t: number) => void;
  quantity?: Quantity;
}) {
  const plot = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(800);
  useEffect(() => {
    if (!plot.current) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(160, entry.contentRect.width)));
    observer.observe(plot.current);
    return () => observer.disconnect();
  }, []);
  const left = 42, right = width - 12, top = 10, bottom = 110;
  const x = (t: number) => left + (right - left) * (t - start) / (end - start || 1);
  const { paths, singles, ticks } = useMemo(() => {
    let lo = 0, hi = 0;
    for (const row of rows) for (const v of valuesAt(row, quantity) ?? []) {
      lo = Math.min(lo, v); hi = Math.max(hi, v);
    }
    const quantum = 10 ** Math.floor(Math.log10(Math.max(1, hi - lo) / 3));
    const step = [1, 2, 5, 10].map(n => n * quantum).find(n => n >= Math.max(1, hi - lo) / 3)!;
    lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step;
    if (lo === hi) { lo -= step; hi += step; }
    const y = (v: number) => bottom - (bottom - top) * (v - lo) / (hi - lo);
    const ticks = Array.from({ length: Math.round((hi - lo) / step) + 1 }, (_, i) => {
      const value = +(lo + i * step).toPrecision(5);
      return { value, y: y(value) };
    });
    const singles: { x: number; y: number; axis: number }[] = [];
    const paths = axes.slice(0, quantity === "heading" ? 1 : 3).map((_, axis) => rows.map((row, i) => {
      const values = valuesAt(row, quantity);
      if (!values) return "";
      const previous = rows[i - 1], next = rows[i + 1];
      const adjacent = (other?: ChartPoint) => {
        const neighbor = other && valuesAt(other, quantity);
        return other && neighbor && Math.abs(other.t-row.t) <= .35 &&
          (quantity === "delta" || Math.abs(neighbor[axis]-values[axis]) <= 180);
      };
      const connected = adjacent(previous);
      if (!connected && !adjacent(next)) {
        singles.push({ x: x(row.t), y: y(values[axis]), axis });
      }
      return (connected ? "L" : "M") + x(row.t).toFixed(2) + " " + y(values[axis]).toFixed(2);
    }).join(""));
    return { paths, singles, ticks };
  }, [rows, start, end, width, quantity]);
  return <div className="motion-chart" ref={plot}>
    <svg viewBox={`0 0 ${width} 138`} role="img" aria-label={{heading: "시간에 따른 책상 위 회전각", rotation: "시간에 따른 롤, 피치, 요 회전 그래프", delta: "시간에 따른 X, Y, Z 변위 그래프"}[quantity]}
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
      {(width < 430 ? [0, .5, 1] : [0, .25, .5, .75, 1]).map(n => <text key={n} x={left + (right - left) * n} y="131"
        textAnchor={n === 1 ? "end" : n === 0 ? "start" : "middle"}>{(start + (end - start) * n).toFixed(1)} s</text>)}
      {paths.map((d, i) => <path key={i} d={d} stroke={colors[i]} fill="none" strokeWidth="2" />)}
      {singles.map((p, i) => <circle key={i} cx={p.x} cy={p.y} r="2" fill={colors[p.axis]} />)}
      {cursor != null && <line className="motion-cursor" x1={x(cursor)} x2={x(cursor)} y1={top} y2={bottom}/>}
    </svg>
  </div>;
}

export function AxisLegend({quantity}: {quantity?: Quantity}) {
  const labels = quantity === "heading" ? ["책상 위 회전"] : quantity === "rotation" ? ["롤", "피치", "요"] : axes;
  return <div className="axis-legend">{labels.map((axis, i) =>
    <span key={axis}><i style={{ background: colors[i] }} />{axis}</span>)}</div>;
}
