import React, { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { rpc } from "../api";
import type { ChartPoint } from "./MotionChart";
import { UtilityAction } from "../ui";

export interface StereoStatus {
  phase: string;
  message: string;
  samples: number;
  minimum: number;
  calibration_id: string | null;
  history: ChartPoint[];
  pose: {
    delta_mm: number[];
    center_mm: number[];
    rotation_deg: number[];
    table_yaw_deg: number | null;
    turns: number;
    frame: number;
    skew_ms: number;
  } | null;
}

type Point = [number, number];
type Selection = { token: string; image: string };

export function StereoControls({ stereo, ready, recording, refresh }: {
  stereo: StereoStatus;
  ready: boolean;
  recording: boolean;
  refresh: () => Promise<void>;
}) {
  const [selection, setSelection] = useState<Selection | null>(null);
  const [points, setPoints] = useState<Point[]>([]);
  const [useSam, setUseSam] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    if (stereo.phase !== "selecting") setSelection(null);
  }, [stereo.phase]);

  async function act(action: string) {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      if (action === "freeze") {
        const snapshot = await rpc<Selection>("stereo.freeze");
        setPoints([]);
        setSelection(snapshot);
      } else {
        await rpc("stereo." + action, action === "start" ? { points, token: selection?.token, use_sam: useSam } : {});
        setSelection(null);
      }
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  const pose = stereo.pose;
  const active = ["calibrating", "tracking", "selecting"].includes(stereo.phase);
  return (
    <section className="sidebar-section" aria-label="두 카메라 상자 추적">
      <strong className="studio-label">두 카메라 상자 추적 · CAM 01 + 02</strong>
      <div role="status">{ready ? stereo.message : "두 슬롯의 실시간 영상 수신을 기다립니다."}</div>
      {stereo.phase === "calibrating" && <span>보정 표본 {stereo.samples} / {stereo.minimum}쌍 이상</span>}
      {pose && ready && (
        <dl className="stereo-readings">
          <dt>중심 X · Y · Z</dt><dd>{pose.center_mm?.map(n => n.toFixed(1)).join(" / ")} mm</dd>
          <dt>ΔX · ΔY · ΔZ</dt><dd>{pose.delta_mm.map(n => n.toFixed(1)).join(" / ")} mm</dd>
          <dt>롤 · 피치 · 요</dt><dd>{pose.rotation_deg.map(n => n.toFixed(1)).join(" / ")} °</dd>
          <dt>책상 요 · 회전</dt><dd>{pose.table_yaw_deg?.toFixed(1) ?? "—"}° · {pose.turns}바퀴</dd>
          <dt>프레임 수신 시각 차</dt><dd>{pose.skew_ms.toFixed(1)} ms</dd>
        </dl>
      )}
      {!active && (
        <UtilityAction disabled={busy || !ready || recording} onClick={() => void act("calibrate")}>
          {stereo.calibration_id ? "체커보드 다시 보정" : "체커보드 보정 시작"}
        </UtilityAction>
      )}
      {stereo.calibration_id && stereo.phase !== "calibrating" && (
        <UtilityAction disabled={busy || !ready || recording} onClick={() => void act("freeze")}>
          상자 앞면 선택
        </UtilityAction>
      )}
      {active && <UtilityAction disabled={busy || recording} onClick={() => void act("stop")}>중지</UtilityAction>}
      {error && !selection && <div role="alert" className="studio-error-banner">{error}</div>}
      {selection && createPortal(
        <div className="stereo-picker" role="dialog" aria-modal="true" aria-label="앞면 네 꼭짓점 선택"
          onKeyDown={e => { if (e.key === "Escape" && !busy) void act("stop"); }}>
          <div className="stereo-picker-body">
            <strong>CAM 01 · 100×100 mm 앞면 선택</strong>
            <span>왼쪽 위부터 시계 방향으로 네 꼭짓점을 누르세요. ({points.length}/4)</span>
            <label><input type="checkbox" checked={useSam} disabled={busy} onChange={e => setUseSam(e.target.checked)} /> SAM 2 윤곽도 사용</label>
            <div className="stereo-picker-image" onClick={e => {
              if (points.length >= 4 || busy) return;
              const r = e.currentTarget.getBoundingClientRect();
              setPoints([...points, [(e.clientX-r.left)/r.width, (e.clientY-r.top)/r.height]]);
            }}>
              <img src={selection.image} alt="꼭짓점을 선택할 1번 카메라 정지 영상" draggable={false} />
              {points.map(([x,y],i) => <b key={i} style={{left: x*100+"%", top: y*100+"%"}}>{i+1}</b>)}
            </div>
            <div className="stereo-picker-actions">
              <UtilityAction autoFocus disabled={busy} onClick={() => void act("stop")}>취소</UtilityAction>
              <UtilityAction disabled={busy || !points.length} onClick={() => setPoints(points.slice(0,-1))}>한 점 취소</UtilityAction>
              <UtilityAction variant="solid" disabled={busy || points.length !== 4} onClick={() => void act("start")}>추적 시작</UtilityAction>
            </div>
            {error && <span role="alert">{error}</span>}
          </div>
        </div>, document.body
      )}
    </section>
  );
}
