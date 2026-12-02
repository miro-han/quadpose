import React, { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Minus, Plus, RotateCcw } from "lucide-react";
import { rpc } from "../api";
import type { ChartPoint, XYZ } from "./MotionChart";

export type Matrix3 = [XYZ, XYZ, XYZ];
export type SceneReference = { delta: XYZ; rotation: Matrix3 };
type ScenePose = { delta: XYZ; rotation: Matrix3 | null; t: number };
type CameraScene = { reference: SceneReference | null; pose: ScenePose | null; trail: ChartPoint[] };
type SceneResponse = CameraScene & { trail_id: string | null; trail_from: number };
const origin: XYZ = [0, 0, 0];
const identity: Matrix3 = [[1,0,0], [0,1,0], [0,0,1]];
const initialView = { yaw: .56, pitch: .47, zoom: 1 };
const axisColors = ["#f18476", "#83d59c", "#79b2ff"];
const corners: XYZ[] = [
  [-50,-50,-25], [50,-50,-25], [50,50,-25], [-50,50,-25],
  [-50,-50,25], [50,-50,25], [50,50,25], [-50,50,25],
];
const faces = [[0,1,2,3], [4,5,6,7], [0,4,5,1], [3,2,6,7], [0,3,7,4], [1,5,6,2]];
const faceColors = ["#428e98", "#346e79", "#68aeb4", "#2f6974", "#397a87", "#599fa8"];
const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
const dot = (a: XYZ, b: XYZ) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const minus = (a: XYZ, b: XYZ): XYZ => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const clamp = (n: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, n));
const transform = (r: Matrix3, v: XYZ, p: XYZ): XYZ =>
  [dot(r[0],v)+p[0], dot(r[1],v)+p[1], dot(r[2],v)+p[2]];

// CSV angles describe R(t) R(zero)^T in fixed CAM 01 axes. The display near
// vertical pitch and the independently resettable segment graph are separate.
export function recordedOrientation(rpy: XYZ | null, reference?: SceneReference | null): Matrix3 | null {
  if (!rpy) return null;
  const [x,y,z] = rpy.map(a => a*Math.PI/180);
  const cx=Math.cos(x), sx=Math.sin(x), cy=Math.cos(y), sy=Math.sin(y), cz=Math.cos(z), sz=Math.sin(z);
  const relative: Matrix3 = [
    [cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx],
    [sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx],
    [-sy, cy*sx, cy*cx],
  ];
  if (!reference) return relative;
  const start = reference.rotation;
  return relative.map(row => [0,1,2].map(j =>
    row[0]*start[0][j] + row[1]*start[1][j] + row[2]*start[2][j])) as Matrix3;
}

type SceneProps = {
  delta: XYZ | null; rotation: Matrix3 | null; reference: SceneReference | null;
  trail: ChartPoint[]; until: number; normalized?: boolean; positionOnlyArchive?: boolean;
};

export const PoseScene = memo(function PoseScene({ delta, rotation, reference, trail, until,
    normalized = false, positionOnlyArchive = false }: SceneProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{id: number; x: number; y: number} | null>(null);
  const [view, setView] = useState(initialView);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const zero = reference?.delta ?? origin;
  const extent = useMemo(() => {
    let radius = 0;
    for (const row of trail) if (row.delta) radius = Math.max(radius, Math.hypot(...minus(row.delta, zero)));
    return Math.max(120, Math.ceil((radius+75)/25)*25);
  }, [trail, zero[0], zero[1], zero[2]]);
  const spacing = Math.max(25, 25 * 2**Math.max(0, Math.ceil(Math.log2(extent/400))));
  const zoomBy = (factor: number) => setView(v => ({...v, zoom: clamp(v.zoom*factor, .3, 6)}));
  const orbit = (dx: number, dy: number) => setView(v => ({
    ...v, yaw: v.yaw+dx, pitch: clamp(v.pitch+dy, -1.48, 1.48),
  }));

  useLayoutEffect(() => {
    const el = canvas.current!;
    const observer = new ResizeObserver(([entry]) => {
      setSize({w: entry.contentRect.width, h: entry.contentRect.height});
    });
    observer.observe(el);
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      zoomBy(Math.exp(clamp(-e.deltaY*.0015, -.45, .45)));
    };
    el.addEventListener("wheel", wheel, {passive: false});
    return () => { observer.disconnect(); el.removeEventListener("wheel", wheel); };
  }, []);

  useLayoutEffect(() => {
    const el = canvas.current, {w,h} = size;
    if (!el || !w || !h) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (el.width !== Math.round(w*dpr) || el.height !== Math.round(h*dpr)) {
      el.width = Math.round(w*dpr); el.height = Math.round(h*dpr);
    }
    const g = el.getContext("2d");
    if (!g) return;
    g.setTransform(dpr,0,0,dpr,0,0);
    g.clearRect(0,0,w,h);
    const a=Math.cos(view.yaw), b=Math.sin(view.yaw), c=Math.cos(view.pitch), d=Math.sin(view.pitch);
    const right: XYZ = [a,0,-b], down: XYZ = [-b*d,c,-a*d], depth: XYZ = [b*c,d,a*c];
    const scale = Math.min(w*.46,h*.43)/extent * view.zoom;
    type Point = [number, number];
    const project = (v: XYZ): Point => [w*.5 + scale*dot(v,right), h*.52 + scale*dot(v,down)];
    function line(p: Point, q: Point, color: string, width = 1) {
      g.beginPath(); g.moveTo(...p); g.lineTo(...q); g.strokeStyle=color; g.lineWidth=width; g.stroke();
    }
    function marker(p: Point, radius: number, color: string) {
      g.beginPath(); g.arc(...p, radius, 0, Math.PI*2); g.fillStyle=color; g.fill();
    }
    const grid = Math.ceil(extent*1.3/spacing)*spacing;
    for (let n=-grid; n<=grid; n+=spacing) {
      const color = n === 0 ? "#344d59" : "#233641";
      line(project([n,0,-grid]),project([n,0,grid]),color);
      line(project([-grid,0,n]),project([grid,0,n]),color);
    }
    g.beginPath();
    let previous: ChartPoint | null = null;
    for (const row of trail) {
      if (row.t > until) break;
      if (!row.delta) { previous=null; continue; }
      const p = project(minus(row.delta,zero));
      if (!previous || row.t-previous.t > .35) g.moveTo(...p); else g.lineTo(...p);
      previous = row;
    }
    if (delta && previous && until > previous.t && until-previous.t <= .35) {
      g.lineTo(...project(minus(delta,zero)));
    }
    g.strokeStyle="#ebbc70"; g.lineWidth=2; g.stroke();

    function triad(p: XYZ, r: Matrix3, length: number, fixed: boolean) {
      const base = project(p);
      for (let i=0; i<3; i++) {
        const v: XYZ = [0,0,0]; v[i]=length;
        const tip = project(transform(r,v,p));
        const dx=tip[0]-base[0], dy=tip[1]-base[1], len=Math.hypot(dx,dy);
        if (len < 2) { marker(tip, 2, axisColors[i]); continue; }
        line(base,tip,axisColors[i],fixed ? 1.4 : 2.8);
        const u=dx/len, q=dy/len;
        g.beginPath(); g.moveTo(...tip);
        g.lineTo(tip[0]-6*u+3*q,tip[1]-6*q-3*u);
        g.lineTo(tip[0]-6*u-3*q,tip[1]-6*q+3*u);
        g.closePath(); g.fillStyle=axisColors[i]; g.fill();
        if (fixed) {
          g.font="600 12px system-ui"; g.textAlign="center"; g.textBaseline="middle";
          g.fillText("XYZ"[i], tip[0]+u*9, tip[1]+q*9);
        }
      }
    }
    const makeBox = (r: Matrix3, p: XYZ) => corners.map(v => transform(r,v,p));
    if (reference || normalized) {
      const ghost = makeBox(reference?.rotation ?? identity, origin).map(project);
      g.setLineDash([4,4]);
      for (const [i,j] of edges) line(ghost[i],ghost[j],"#a3b3bb",1.2);
      g.setLineDash([]);
    }
    triad(origin, identity, Math.min(150,extent*.78), true);
    if (!delta) return;
    const p = minus(delta,zero);
    if (!rotation) {
      const center = project(p);
      marker(center,6,"#efbf72"); marker(center,2,"#151e26");
      return;
    }
    const body = makeBox(rotation,p), points = body.map(project);
    const byDepth = faces.map((ids,i) => ({ids,i,depth:ids.reduce((sum,j) => sum+dot(body[j],depth),0)}));
    for (const face of byDepth.sort((left,right) => right.depth-left.depth)) {
      g.beginPath(); face.ids.forEach((j,k) => k ? g.lineTo(...points[j]) : g.moveTo(...points[j]));
      g.closePath(); g.fillStyle=faceColors[face.i]; g.fill();
      g.strokeStyle="#9bd1d2"; g.lineWidth=1.1; g.stroke();
    }
    triad(p,rotation,62,false);
    marker(project(p),2.5,"#e8f5f4");
  }, [size, view, extent, spacing, delta, rotation, reference, zero, trail, until, normalized]);

  const state = !delta ? "위치·회전 미측정" : !rotation ? "중심만 측정" : "위치·회전 측정";
  return <div className="pose-scene" aria-label="CAM 01 기준 3D 자세">
    <div className="pose-viewport">
      <canvas ref={canvas} tabIndex={0} role="img" aria-label={`상자 3D 자세 · ${state}. 드래그 또는 방향키로 시점 회전, 휠로 확대`}
        onPointerDown={e => { if (e.button !== 0) return; e.currentTarget.focus({preventScroll:true});
          e.currentTarget.setPointerCapture(e.pointerId); drag.current={id:e.pointerId,x:e.clientX,y:e.clientY}; }}
        onPointerMove={e => { const p=drag.current; if (p?.id !== e.pointerId) return;
          orbit((e.clientX-p.x)*.009,(e.clientY-p.y)*.009); p.x=e.clientX; p.y=e.clientY; }}
        onLostPointerCapture={() => {drag.current=null;}}
        onDoubleClick={() => setView(initialView)}
        onKeyDown={e => {
          const steps: Record<string, [number,number]> = {ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,-.12],ArrowDown:[0,.12]};
          if (steps[e.key]) { e.preventDefault(); orbit(...steps[e.key]); }
          if (e.key === "Home") { e.preventDefault(); setView(initialView); }
        }}/>
      <div className="pose-frame-label">CAM 01 고정축 <span>격자 {spacing} mm</span></div>
      <div className="pose-tools">
        <button title="축소" aria-label="3D 축소" onClick={() => zoomBy(1/1.25)}><Minus/></button>
        <button title="확대" aria-label="3D 확대" onClick={() => zoomBy(1.25)}><Plus/></button>
        <button title="시점 초기화" aria-label="3D 시점 초기화" onClick={() => setView(initialView)}><RotateCcw/></button>
      </div>
    </div>
    <div className="pose-caption">
      {(reference || normalized) && <span className="pose-key"><i className="reference"/>{normalized ? "시작 방향 정규화" : "기준 자세"}</span>}
      <span className="pose-key"><i className={rotation ? "current" : "center"}/>{rotation ? "현재 자세" : "현재 중심"}</span>
      <span className="pose-key"><i className="trail"/>중심 궤적</span>
      <strong>{positionOnlyArchive ? "CAM 01 회전 기록 없음" : state}</strong>
    </div>
  </div>;
});

export function LivePoseScene() {
  const [scene, setScene] = useState<CameraScene>({reference:null, pose:null, trail:[]});
  useEffect(() => {
    let active=true, timer: number, expiry: number;
    let trailId: string | null = null, trail: ChartPoint[] = [];
    const clearPose = () => setScene(s => s.pose ? {...s,pose:null} : s);
    const poll = async () => {
      try {
        const sample = await rpc<SceneResponse>("stereo.scene", {trail_id: trailId, trail_cursor: trail.length});
        if (!active) return;
        window.clearTimeout(expiry);
        if (sample.trail_id !== trailId || sample.trail_from === 0) trail = sample.trail;
        else if (sample.trail.length) trail = trail.concat(sample.trail);
        trailId = sample.trail_id;
        setScene({reference:sample.reference, pose:sample.pose, trail});
        expiry=window.setTimeout(clearPose,350);
      } catch { if (active) clearPose(); }
      if (active) timer=window.setTimeout(poll, document.hidden ? 500 : 40);
    };
    void poll();
    return () => { active=false; window.clearTimeout(timer); window.clearTimeout(expiry); };
  }, []);
  return <PoseScene delta={scene.pose?.delta ?? null} rotation={scene.pose?.rotation ?? null}
    reference={scene.reference} trail={scene.trail} until={scene.pose?.t ?? Infinity}/>;
}
