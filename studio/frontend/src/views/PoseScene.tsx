import React, { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Minus, Plus, RotateCcw } from "lucide-react";
import { rpc } from "../api";
import type { ChartPoint, Quaternion, XYZ } from "./MotionChart";
import {frdVector, opticalIndexForFrd} from "./MotionChart";

export type Matrix3 = [XYZ, XYZ, XYZ];
export type SceneShape = { id: string; label: string; vertices_mm: XYZ[]; faces: number[][] };
export type SceneReference = { delta: XYZ; rotation: Matrix3 };
export type SceneCamera = { slot: number; center_mm: XYZ; forward: XYZ; image_plane_mm: XYZ[] };
type ScenePose = { optical_q?: Quaternion | null; delta: XYZ; center_mm: XYZ; rotation: Matrix3 | null; used_slots: number[]; t: number };
type SceneTrailPoint = ChartPoint & { center?: XYZ | null };
type SceneResponse = { reference: SceneReference | null; pose: ScenePose | null; trail: ChartPoint[];
  tracking_origin_mm: XYZ | null; cameras?: SceneCamera[]; calibration_id: string | null;
  trail_id: string | null; trail_from: number; scene_time_s?: number; shape_id?: string | null; shape?: SceneShape };
export const noCameras: SceneCamera[] = [];
export const noSlots: number[] = [];
const sceneHoldSeconds = .35;

export function recentSceneSample<T extends {t: number}>(sample: T | undefined | null, time: number): T | null {
  return sample && time < sample.t + sceneHoldSeconds ? sample : null;
}
const origin: XYZ = [0, 0, 0];
const identity: Matrix3 = [[1,0,0], [0,1,0], [0,0,1]];
const initialView = { yaw: 0, pitch: 0, zoom: 1 };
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
const plus = (a: XYZ, b: XYZ, scale = 1): XYZ => [a[0]+scale*b[0], a[1]+scale*b[1], a[2]+scale*b[2]];
const clamp = (n: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, n));
const transform = (r: Matrix3, v: XYZ, p: XYZ): XYZ =>
  [dot(r[0],v)+p[0], dot(r[1],v)+p[1], dot(r[2],v)+p[2]];

function prepareMesh(shape: SceneShape) {
  const vertices = shape.vertices_mm;
  const normals = shape.faces.map(([a,b,c]) => {
    const u = minus(vertices[b],vertices[a]), v = minus(vertices[c],vertices[a]);
    const n: XYZ = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]];
    const length = Math.hypot(...n) || 1;
    return n.map(value => value/length) as XYZ;
  });
  const boundary = new Map<number, {a:number; b:number; first:number; second?:number}>();
  shape.faces.forEach((face,i) => face.forEach((a,k) => {
    const b = face[(k+1)%face.length];
    const key = Math.min(a,b)*vertices.length+Math.max(a,b);
    const edge = boundary.get(key);
    if (edge) edge.second=i;
    else boundary.set(key,{a,b,first:i});
  }));
  return {vertices, faces:shape.faces, normals, edges:Array.from(boundary.values()),
    radius:vertices.reduce((r,v) => Math.max(r,Math.hypot(...v)),0)};
}

// CSV angles describe R(t) R(zero)^T in fixed CAM 01 axes. The display near
// vertical pitch and the independently resettable segment graph are separate.
export function quaternionMatrix(q: Quaternion): Matrix3 {
  const [w,x,y,z] = q;
  return [[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
    [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
    [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]];
}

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
  center: XYZ | null; trackingOrigin: XYZ | null; cameras: SceneCamera[]; usedSlots?: number[] | null;
  trail: SceneTrailPoint[]; until: number; normalized?: boolean; positionOnlyArchive?: boolean;
  archived?: boolean; heldPosition?: boolean; heldRotation?: boolean;
  shape?: SceneShape | null; shapeId?: string | null; awaitingShape?: boolean; previewCad?: boolean;
};

// CAM 01 positions and displacements have different origins, even when their axes agree.
function scenePosition(delta: XYZ | null, center: XYZ | null | undefined, wide: boolean, offset: XYZ | null) {
  if (wide && center) return center;
  return delta && offset ? plus(delta, offset) : null;
}

export const PoseScene = memo(function PoseScene({ delta, center, rotation, reference, trail, until,
    cameras, trackingOrigin, usedSlots, normalized = false, positionOnlyArchive = false, archived = false,
    heldPosition = false, heldRotation = false, shape, shapeId, awaitingShape = false, previewCad = false }: SceneProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{id: number; x: number; y: number} | null>(null);
  const [view, setView] = useState(initialView);
  const [chosenFocus, setFocus] = useState<"rig" | "box" | null>(null);
  const focus = chosenFocus ?? (archived && shapeId ? "box" : "rig");
  const mesh = useMemo(() => shape ? prepareMesh(shape) : null,[shape]);
  const bodyRadius = mesh?.radius ?? 75;
  const label = shape?.label ?? (awaitingShape ? "영상 복원 대기" : shapeId ? "형상 기록 없음" : "상자");
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [fontReady, setFontReady] = useState(false);
  useEffect(() => {
    let active = true;
    document.fonts.load('600 12px "Pretendard Variable"', "시작 자세 CAM 01").then(
      () => { if (active) setFontReady(true); }, () => {});
    return () => { active = false; };
  }, []);
  const zero = reference?.delta ?? origin;
  const wide = cameras.length > 0 && focus === "rig";
  const offset = useMemo(() => wide ? trackingOrigin : minus(origin,zero),
    [wide, trackingOrigin?.[0], trackingOrigin?.[1], trackingOrigin?.[2], zero[0], zero[1], zero[2]]);
  const centerPoint = scenePosition(delta, center, wide, offset);
  const bodyRotation = wide && normalized ? null : rotation;
  const ghost = wide ? reference && offset && plus(offset,zero) : reference || normalized ? origin : null;
  const yaw = view.yaw + (wide ? .18 : mesh ? .14 : .56), basePitch = wide ? .86 : mesh ? .18 : .47, pitch = basePitch + view.pitch;
  const frame = useMemo(() => {
    const a=Math.cos(yaw), b=Math.sin(yaw), c=Math.cos(pitch), d=Math.sin(pitch);
    const right: XYZ = [a,0,-b], down: XYZ = [-b*d,c,-a*d], depth: XYZ = [b*c,d,a*c];
    let radius=0, extent=150, minX=0, maxX=0, minY=0, maxY=0;
    function include(p: XYZ, margin = 0) {
      const x=dot(p,right), y=dot(p,down);
      minX=Math.min(minX,x-margin); maxX=Math.max(maxX,x+margin);
      minY=Math.min(minY,y-margin); maxY=Math.max(maxY,y+margin);
      extent=Math.max(extent,Math.abs(p[0])+margin,Math.abs(p[2])+margin);
    }
    if (wide) {
      include([120,0,0]); include([0,120,0]); include([0,0,120]);
      for (const cam of cameras) {
        include(cam.center_mm); include(plus(cam.center_mm,cam.forward,145));
        cam.image_plane_mm.forEach(p => include(p));
      }
      if (ghost) include(ghost,bodyRadius);
    }
    for (const row of trail) {
      const p = scenePosition(row.delta,row.center,wide,offset);
      if (p && wide) include(p,bodyRadius); else if (p) radius = Math.max(radius, Math.hypot(...p));
    }
    if (!wide) {
      extent=mesh ? bodyRadius*1.08 : Math.max(120,Math.ceil((radius+bodyRadius)/25)*25);
      return {right,down,depth,extent,midX:0,midY:0,halfX:extent,halfY:extent};
    }
    return {right,down,depth,extent,midX:(minX+maxX)/2,midY:(minY+maxY)/2,
      halfX:Math.max(75,(maxX-minX)/2),halfY:Math.max(75,(maxY-minY)/2)};
  }, [trail, cameras, wide, offset, ghost?.[0], ghost?.[1], ghost?.[2], yaw, pitch, mesh, bodyRadius]);
  const {extent} = frame;
  const spacing = Math.max(25, 25 * 2**Math.max(0, Math.ceil(Math.log2(extent/400))));
  const zoomBy = (factor: number) => setView(v => ({...v, zoom: clamp(v.zoom*factor, .3, 6)}));
  const orbit = (dx: number, dy: number) => setView(v => ({
    ...v, yaw: v.yaw+dx, pitch: clamp(basePitch+v.pitch+dy,-1.48,1.48)-basePitch,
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
    // Keep the live monitor's raster workload bounded on large and high-DPI displays.
    const dpr = Math.min(2, window.devicePixelRatio || 1, archived ? Infinity : Math.sqrt(1920*1080/(w*h)));
    if (el.width !== Math.round(w*dpr) || el.height !== Math.round(h*dpr)) {
      el.width = Math.round(w*dpr); el.height = Math.round(h*dpr);
    }
    const g = el.getContext("2d");
    if (!g) return;
    g.setTransform(dpr,0,0,dpr,0,0);
    g.clearRect(0,0,w,h);
    const {right, down, depth, halfX, halfY} = frame;
    const follow = !wide && mesh ? centerPoint ?? ghost : null;
    const midX = follow ? dot(follow,right) : frame.midX, midY = follow ? dot(follow,down) : frame.midY;
    const scale = Math.min(Math.max(w*.5-42,w*.3)/halfX, Math.max(h*.5-32,h*.3)/halfY) * view.zoom;
    type Point = [number, number];
    const project = (v: XYZ): Point =>
      [w*.5 + scale*(dot(v,right)-midX), h*.51 + scale*(dot(v,down)-midY)];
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
    let previous: SceneTrailPoint | null = null;
    for (const row of trail) {
      if (row.t > until) break;
      const position = scenePosition(row.delta,row.center,wide,offset);
      if (!position) { previous=null; continue; }
      const p = project(position);
      if (!previous || row.t-previous.t > .35) g.moveTo(...p); else g.lineTo(...p);
      previous = row;
    }
    if (centerPoint && !heldPosition && previous && until > previous.t && until-previous.t <= .35) {
      g.lineTo(...project(centerPoint));
    }
    g.strokeStyle="#ebbc70"; g.lineWidth=2; g.stroke();

    function triad(p: XYZ, r: Matrix3, length: number, fixed: boolean) {
      const base = project(p);
      for (let i=0; i<3; i++) {
        // Geometry and projection use optical coordinates. Draw the FRD axes in that basis.
        const v: XYZ = [0,0,0]; v[opticalIndexForFrd[i]]=length;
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
          g.font='600 12px "Pretendard Variable", sans-serif'; g.textAlign="center"; g.textBaseline="middle";
          g.fillText("XYZ"[i], tip[0]+u*9, tip[1]+q*9);
        }
      }
    }
    const makeBox = (r: Matrix3, p: XYZ) => corners.map(v => transform(r,v,p));
    function drawMesh(r: Matrix3, p: XYZ, referenceOnly: boolean) {
      if (!mesh) return;
      const body = mesh.vertices.map(v => transform(r,v,p));
      const points = body.map(project);
      const normals = mesh.normals.map(n => transform(r,n,origin));
      const front = normals.map(n => dot(n,depth)<0);
      if (referenceOnly) {
        g.beginPath();
        for (const {a,b,first,second} of mesh.edges) {
          if (front[first] === (second != null && front[second])) continue;
          g.moveTo(...points[a]); g.lineTo(...points[b]);
        }
        g.strokeStyle="#a3b3bb"; g.lineWidth=1; g.stroke();
        return;
      }
      const z = body.map(v => dot(v,depth));
      const visible = mesh.faces.flatMap((ids,i) => front[i] ?
        [{ids,i,z:ids.reduce((s,j) => s+z[j],0)/ids.length}] : []);
      visible.sort((a,b) => b.z-a.z);
      for (const {ids,i} of visible) {
        const n=normals[i];
        const light = clamp(.48-.30*dot(n,down)-.30*dot(n,depth)-.16*dot(n,right),.2,1);
        g.fillStyle=g.strokeStyle=`rgb(${Math.round(33+61*light)},${Math.round(68+111*light)},${Math.round(76+110*light)})`;
        g.beginPath();
        ids.forEach((j,k) => k ? g.lineTo(...points[j]) : g.moveTo(...points[j]));
        g.closePath(); g.fill(); g.lineWidth=.65; g.stroke();
      }
    }
    if (ghost && mesh) drawMesh(reference?.rotation ?? identity,ghost,true);
    else if (ghost && !shapeId && !awaitingShape) {
      const outline = makeBox(reference?.rotation ?? identity, ghost).map(project);
      g.setLineDash([4,4]);
      for (const [i,j] of edges) line(outline[i],outline[j],"#a3b3bb",1.2);
      g.setLineDash([]);
    }
    triad(origin, identity, wide ? 120 : Math.min(150,extent*.78), true);
    if (wide) {
      for (const cam of cameras) {
        const base = project(cam.center_mm), plane = cam.image_plane_mm.map(project);
        const color = "#a4b9d6";
        for (let i=0; i<plane.length; i++) {
          line(base,plane[i],color,1); line(plane[i],plane[(i+1)%plane.length],color,1.4);
        }
        const tip = project(plus(cam.center_mm,cam.forward,145));
        line(base,tip,color,1.8); marker(tip,2,color);
        marker(base,3.4,usedSlots?.includes(cam.slot) ? "#76e4cf" : color);
        const labelRight = base[0] >= tip[0];
        const labelX=base[0]+(labelRight ? 7 : -7), labelY=base[1]+(base[1] > tip[1] ? 12 : -5);
        g.font='600 11px "Pretendard Variable", sans-serif'; g.textAlign=labelRight ? "left" : "right"; g.textBaseline="bottom";
        const label = "CAM " + String(cam.slot).padStart(2,"0");
        g.strokeStyle="#101a22"; g.lineWidth=3;
        g.strokeText(label,labelX,labelY); g.fillStyle=color; g.fillText(label,labelX,labelY);
      }
    }
    const p = centerPoint;
    if (!p) {
      if (previewCad && !wide && mesh) drawMesh(identity,origin,false);
      return;
    }
    if (!bodyRotation || awaitingShape || (shapeId && !mesh)) {
      const point = project(p);
      marker(point,6,"#efbf72"); marker(point,2,"#151e26");
      return;
    }
    if (mesh) {
      drawMesh(bodyRotation,p,false);
      triad(p,bodyRotation,bodyRadius*.8,false);
      marker(project(p),2.5,"#e8f5f4");
      return;
    }
    const body = makeBox(bodyRotation,p), points = body.map(project);
    const byDepth = faces.map((ids,i) => ({ids,i,depth:ids.reduce((sum,j) => sum+dot(body[j],depth),0)}));
    for (const face of byDepth.sort((left,right) => right.depth-left.depth)) {
      g.beginPath(); face.ids.forEach((j,k) => k ? g.lineTo(...points[j]) : g.moveTo(...points[j]));
      g.closePath(); g.fillStyle=faceColors[face.i]; g.fill();
      g.strokeStyle="#9bd1d2"; g.lineWidth=1.1; g.stroke();
    }
    triad(p,bodyRotation,62,false);
    marker(project(p),2.5,"#e8f5f4");
  }, [size, view.zoom, extent, spacing, frame, centerPoint, bodyRotation, reference, ghost, trail, until,
    wide, offset, cameras, usedSlots, heldPosition, mesh, bodyRadius, shapeId, awaitingShape, previewCad, fontReady, archived]);

  const state = previewCad && !wide && mesh ? "설계 모델 미리보기 · 자세 미측정"
    : !centerPoint ? (wide && delta ? "물체 절대 위치 기록 없음" : "위치·회전 미측정")
    : heldPosition ? (bodyRotation ? "직전 자세 유지" : "직전 중심 유지")
    : bodyRotation && heldRotation ? "중심 측정 · 직전 방향 유지"
    : wide && rotation && normalized ? "중심 측정 · 시작 방향 기록 없음"
    : positionOnlyArchive ? "CAM 01 회전 기록 없음" : !bodyRotation ? "중심만 측정" : "위치·회전 측정";
  return <div className="pose-scene" aria-label="CAM 01 기준 3D 자세">
    <div className="pose-viewport">
      <canvas ref={canvas} tabIndex={0} role="img" data-shape-id={shapeId ?? (awaitingShape ? "pending" : "cuboid")} data-face-count={mesh?.faces.length ?? (shapeId || awaitingShape ? 0 : 6)}
        aria-label={`${wide ? "보정 카메라 "+cameras.length+"대와 " : ""}${label} 3D 자세 · ${state}. 드래그 또는 방향키로 시점 회전, 휠로 확대`}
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
      <div className="pose-frame-label">{wide ? "CAM 01 광학 중심" : "시작 자세"} · X 전방 / Y 오른쪽 / Z 아래 <span>격자 {spacing} mm</span></div>
      <div className="pose-tools">
        <button title="축소" aria-label="3D 축소" onClick={() => zoomBy(1/1.25)}><Minus/></button>
        <button title="확대" aria-label="3D 확대" onClick={() => zoomBy(1.25)}><Plus/></button>
        <button title="시점 초기화" aria-label="3D 시점 초기화" onClick={() => setView(initialView)}><RotateCcw/></button>
      </div>
    </div>
    <div className="pose-caption">
      {cameras.length > 0 && <div className="pose-scope" role="group" aria-label="3D 표시 범위">
        {(["rig","box"] as const).map(scope => <button key={scope} aria-pressed={focus===scope}
          onClick={() => {setFocus(scope); setView(initialView);}}>{scope==="rig" ? "전체 배치" : shapeId ? "물체 확대" : "상자 확대"}</button>)}</div>}
      {ghost && <span className="pose-key"><i className="reference"/>{normalized ? "시작 방향 정규화" : "기준 자세"}</span>}
      <span className="pose-key"><i className={bodyRotation ? "current" : "center"}/>{label} {bodyRotation ? "자세" : shapeId ? "기준점" : "중심"}</span>
      <span className="pose-key"><i className="trail"/>{shapeId ? "기준점" : "중심"} 궤적</span>
      {wide && usedSlots != null && <span className="pose-key pose-camera-slots"><i className="camera"/>
        측정 CAM {usedSlots.map(s => String(s).padStart(2,"0")).join(" · ") || "—"}</span>}
      <strong>{state}</strong>
    </div>
    {cameras.length > 0 ? <details className="pose-coordinates"><summary>보정 카메라 좌표 · CAM 01 FRD · mm</summary>
      <table aria-label="CAM 01 기준 보정 카메라 위치"><thead><tr><th>카메라</th><th>X</th><th>Y</th><th>Z</th>
        {usedSlots != null && <th>현재 측정</th>}</tr></thead>
        <tbody>{cameras.map(cam => <tr key={cam.slot}><th>CAM {String(cam.slot).padStart(2,"0")}</th>
          {frdVector(cam.center_mm)?.map((n,i) => <td key={i}>{n.toFixed(1)}</td>)}
          {usedSlots != null && <td>{usedSlots.includes(cam.slot) ? "기여" : "—"}</td>}</tr>)}</tbody></table>
    </details> : archived && <div className="pose-coordinates">촬영 당시의 카메라 보정 기록 없음</div>}
  </div>;
});

export function LivePoseScene({tracking, previewModel}: {tracking: boolean; previewModel: string}) {
  const [scene, setScene] = useState<SceneProps>({reference:null, delta:null, center:null, rotation:null,
    trackingOrigin:null, trail:[], until:Infinity, cameras:noCameras, usedSlots:noSlots});
  useEffect(() => {
    let active=true, timer: number, expiry: number;
    let trailId: string | null = null, trail: ChartPoint[] = [];
    let calibrationId: string | null = null, cameras: SceneCamera[] = noCameras;
    let shapeId: string | null = null, shape: SceneShape | null = null;
    let position: ScenePose | null = null, oriented: ScenePose | null = null;
    let localOrigin = 0;
    setScene(s => ({...s, shape:null, shapeId:null, delta:null, center:null, rotation:null, heldPosition:false, heldRotation:false, usedSlots:noSlots}));
    const poll = async () => {
      try {
        const sample = await rpc<SceneResponse>("stereo.scene",
          {trail_id: trailId, trail_cursor: trail.length, known_calibration: calibrationId,
            known_shape: shape && shapeId, preview_model: previewModel});
        if (!active) return;
        window.clearTimeout(expiry);
        if (sample.trail_id !== trailId || sample.calibration_id !== calibrationId || (sample.shape_id ?? null) !== shapeId) {
          position = null;
          oriented = null;
        }
        if ((sample.shape_id ?? null) !== shapeId) shape=null;
        shapeId=sample.shape_id ?? null;
        if (sample.shape && sample.shape.id === shapeId) shape=sample.shape;
        if (sample.trail_id !== trailId || sample.trail_from === 0) trail = sample.trail;
        else if (sample.trail.length) trail = trail.concat(sample.trail);
        trailId = sample.trail_id;
        if (sample.cameras) cameras = sample.cameras;
        calibrationId = sample.calibration_id;
        const receivedAt = performance.now();
        if (sample.pose) {
          if (sample.pose.t !== position?.t) localOrigin = receivedAt - sample.pose.t * 1000;
          position = sample.pose;
          if (sample.pose.optical_q || sample.pose.rotation) oriented = sample.pose;
        }
        // Older servers omit the scene clock. Anchor their sample times only on new measurements.
        const sceneTime = sample.scene_time_s ?? (receivedAt - localOrigin) / 1000;
        function display() {
          const now = sceneTime + (performance.now() - receivedAt) / 1000;
          const p = recentSceneSample(position, now);
          const r = recentSceneSample(oriented, now);
          const measured = recentSceneSample(sample.pose, now);
          setScene({delta:p?.delta ?? null, center:p?.center_mm ?? null, rotation:r?.optical_q ? quaternionMatrix(r.optical_q) : r?.rotation ?? null,
            heldPosition:!!p && !measured, heldRotation:!!r && !measured?.rotation,
            usedSlots:measured?.used_slots ?? noSlots, reference:sample.reference, shape, shapeId,
            trackingOrigin:sample.tracking_origin_mm, trail, until:measured?.t ?? Infinity, cameras});
          if (p) {
            const nextExpiry = Math.min(p.t, r?.t ?? Infinity) + sceneHoldSeconds;
            expiry = window.setTimeout(display, Math.ceil((nextExpiry - now) * 1000));
          }
        }
        display();
      } catch { /* The last successful response already scheduled its expiry. */ }
      if (active) timer=window.setTimeout(poll, !tracking ? 1200 : document.hidden ? 500 : 40);
    };
    void poll();
    return () => { active=false; window.clearTimeout(timer); window.clearTimeout(expiry); };
  }, [tracking, previewModel]);
  return <PoseScene {...scene} previewCad={!tracking && previewModel === "cad" && scene.shapeId?.startsWith("step-")}
    awaitingShape={!tracking && previewModel !== "cuboid" && !scene.shape}/>;
}
