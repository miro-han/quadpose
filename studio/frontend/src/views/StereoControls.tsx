import React, { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { rpc } from "../api";
import type { ChartPoint, RotationPoint } from "./MotionChart";
import { UtilityAction } from "../ui";
import { recoveryLabel, type KeypointRecovery } from "./measurementStatus";

interface CalibrationProgress {
  stage: string;
  cameras: { slot: number; corners: number | null }[];
  skew_ms: number | null;
  limit_ms: number;
  check_limit_hz?: number;
  last_validation?: { message: string; samples: number; attempt: number } | null;
}

const calibrationStages: Record<string, string> = {
  waiting: "카메라 영상 대기",
  sync: "동시 프레임 대기",
  detect: "보드 교점 확인",
  diversity: "새 보드 자세 수집",
  solving: "보정값 계산 및 검증",
};

// Older Studio servers expose solve_pair failures only in the transient status message.
const legacySolveFailure = /^(?:CAM \d+·\d+ · )?(?:독립 검증 오차 |독립 검사용 보드 자세를 |공통 교점 방향을 |1번 영상의 판 자세를 |\d+번 기준으로 판을 화면 상하좌우와 |\d+번 내부 보정이 불안정|보정값이 불안정|두 카메라 사이 보정이 불안정)/;

interface MeasurementReadings extends RotationPoint {
  center_mm: number[];
  rotation_deg: number[] | null;
  frd_extrinsic_deg?: number[] | null;
  frd_intrinsic_deg?: number[] | null;
  segment_deg?: number[] | null;
  table_yaw_deg: number | null;
  turns: number;
  skew_ms: number;
  held_position?: boolean;
  held_rotation?: boolean;
}

export interface StereoStatus {
  phase: string;
  message: string;
  samples: number;
  minimum: number;
  calibration_id: string | null;
  pose_frame_slot?: number;
  segment_readout?: boolean;
  assist_supported?: boolean;
  assist_enabled?: boolean;
  primary_count?: number;
  assist_count?: number;
  assist_status?: { candidates: number; agreements: number; disagreements: number; skipped_frames: number; error: string | null } | null;
  continuous_preview?: boolean;
  frame_detection?: boolean;
  tracking_method?: "current_frame" | "vision" | "cad" | null;
  vision_available?: boolean;
  needs_rotation_reference?: boolean;
  can_reset_rotation_reference?: boolean;
  keypoint_recovery?: KeypointRecovery | null;
  calibration_progress?: CalibrationProgress | null;
  history: ChartPoint[];
  plot_origin_mm?: number[] | null;
  slots: number[];
  readings?: MeasurementReadings | null;
  pose: MeasurementReadings & {
    delta_mm: number[];
    source?: "primary" | "assist" | "position_only";
    output_age_ms?: number;
    used_slots?: number[];
    frame: number;
  } | null;
}

type Point = [number, number];
type FaceView = { slot: number; image: string; candidates: Point[][] };
type Selection = { token: string; source_slot: number; sources: FaceView[]; verified: boolean };

export function StereoControls({ stereo, ready, recording, refresh, recordButton, modelChoice, setModelChoice }: {
  stereo: StereoStatus;
  ready: boolean;
  recording: boolean;
  refresh: () => Promise<void>;
  recordButton: React.ReactNode;
  modelChoice: string;
  setModelChoice: (value: string) => void;
}) {
  const [selection, setSelection] = useState<Selection | null>(null);
  const [points, setPoints] = useState<Point[]>([]);
  const [candidate, setCandidate] = useState(0);
  const [sourceSlot, setSourceSlot] = useState(1);
  const source = selection?.sources.find(view => view.slot === sourceSlot);
  function selectView(view: FaceView) {
    setSourceSlot(view.slot); setCandidate(0);
    setPoints(view.candidates[0] ?? []);
  }
  const [useSam, setUseSam] = useState(false);
  const [assist, setAssist] = useState(true);
  const model = stereo.vision_available ? modelChoice : "cuboid";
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
      if (action === "recognize") {
        const snapshot = await rpc<Selection>("stereo.recognize");
        selectView(snapshot.sources.find(view => view.slot === snapshot.source_slot)!);
        setSelection(snapshot);
      } else {
        const params = action === "start" ? { points, token: selection?.token, use_sam: useSam, source_slot: sourceSlot }
          : action === "autotrack" ? { assist: assist && model === "cuboid", model } : {};
        await rpc("stereo." + action, params);
        setSelection(null);
      }
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  const phase = stereo.phase;
  const calibrating = phase === "calibrating";
  const tracking = phase === "tracking";
  const selecting = phase === "selecting";
  const calibrated = Boolean(stereo.calibration_id);
  const progress = calibrating ? stereo.calibration_progress : null;
  const enoughSamples = stereo.samples >= stereo.minimum;
  const legacy = calibrating && enoughSamples && progress?.last_validation === undefined;
  const previousSamples = useRef(stereo.samples);
  const [observedFailure, setObservedFailure] = useState<{ samples: number; message: string } | null>(null);
  useEffect(() => {
    if (legacy && legacySolveFailure.test(stereo.message)) {
      setObservedFailure({ samples: stereo.samples, message: stereo.message });
    } else if (!legacy || stereo.samples < previousSamples.current) {
      setObservedFailure(null);
    }
    previousSamples.current = stereo.samples;
  }, [legacy, stereo.samples, stereo.message]);
  const lastValidation = legacy && stereo.samples >= previousSamples.current ? observedFailure : progress?.last_validation;
  const solving = progress?.stage === "solving";
  let title = "추적할 물체 준비";
  let hint = "세 영상에 물체가 보이면 인식을 시작하세요.";
  if (calibrating) {
    title = calibrationStages[progress?.stage ?? ""] ?? "체커보드 보정 중";
    hint = stereo.message;
  } else if (!ready) {
    title = "카메라 입력 확인"; hint = "CAM 01·02·03의 영상 수신을 기다립니다.";
  } else if (recording) {
    title = tracking ? "움직임 기록 중" : "원본 영상 녹화 중";
    hint = tracking ? stereo.message : "녹화를 마치면 촬영 파일을 저장합니다.";
  } else if (tracking) {
    title = stereo.pose ? (stereo.tracking_method === "cad" ? "STEP 계단형 물체 추적 중" :
      stereo.tracking_method === "vision" ? "영상 복원 물체 추적 중" : "상자 추적 중") : "측정 대기";
    hint = stereo.message;
  } else if (selecting) {
    title = "물체 인식"; hint = "검출한 앞면이 추적할 상자인지 확인하세요.";
  } else if (phase === "ready" && calibrated) {
    title = "검증된 보정값 적용 완료";
    hint = model === "cuboid" ? "세 카메라에 상자를 보여주고 물체 인식을 시작하세요." : "세 카메라에 물체 하나가 보이도록 잠시 정지시킨 뒤 시작하세요.";
  }
  return (
    <section className="sidebar-section" aria-label="추적 제어">
      <div className={tracking ? "tracking-status" : undefined} aria-live={calibrating ? "polite" : undefined}>
        <h2>{title}</h2><p>{hint}</p>
        {tracking && stereo.keypoint_recovery && <p title={stereo.keypoint_recovery.error ?? undefined}>{recoveryLabel(stereo.keypoint_recovery)}</p>}
      </div>
      <div className="sidebar-section">
        {phase === "ready" && stereo.vision_available && !recording &&
          <label>추적 방식 <select value={model} onChange={e => setModelChoice(e.target.value)} disabled={busy}>
            <option value="cad">계단형 물체 · STEP 모델</option><option value="cuboid">기존 직육면체 실험</option>
            <option value="vision">영상에서 자동 복원</option>
          </select></label>}
        {phase === "ready" && calibrated && stereo.assist_supported && model === "cuboid" && !recording &&
          <label><input type="checkbox" checked={assist} disabled={busy} onChange={e => setAssist(e.target.checked)}/> 보조 융합</label>}
        {(calibrating || selecting || tracking) && !recording &&
          <UtilityAction variant="danger" disabled={busy} onClick={() => void act("stop")}>
            {tracking ? "추적 종료" : calibrating ? (stereo.samples > 0 ? "표본 지우고 보정 취소" : "보정 취소") : "취소"}
          </UtilityAction>}
        {tracking || recording ? recordButton : !calibrating &&
          <UtilityAction variant="solid" disabled={busy || !ready || phase === "waiting"}
            onClick={() => void act(calibrated && stereo.frame_detection ? "autotrack" : "recognize")}>
            {busy ? "인식 중…" : calibrated && stereo.frame_detection ? "물체 인식 · 추적 시작" : "물체 인식"}</UtilityAction>}
        {tracking && !recording && (stereo.can_reset_rotation_reference ?? stereo.needs_rotation_reference) &&
          <UtilityAction disabled={busy} onClick={() => void act("rotation_reference")}>현재 회전을 0°로 설정</UtilityAction>}
      </div>
      {calibrating && <div className="calibration-feedback">
        <div className="calibration-summary">
          <strong>수집한 표본 {stereo.samples}세트 <small>{stereo.minimum}세트부터 자동 검증</small></strong>
          <span>체커보드 내부 교점 8×6 · 한 칸 25 mm</span>
        </div>
        {enoughSamples && <div className="calibration-validation" role="status">
          {solving ? <strong>계산 중 · 판을 잠시 내려놓아도 됩니다.</strong> : !lastValidation &&
            <strong>최소 표본을 모았습니다. 검증을 통과하면 자동 저장됩니다.</strong>}
          {lastValidation && <>
            <strong>{solving ? "직전 검증 보류" : "검증 보류"} · {lastValidation.samples}세트
              {progress?.last_validation && `에서 ${progress.last_validation.attempt}차 검증`}</strong>
            <span>{lastValidation.message}</span>
          </>}
        </div>}
        {progress && <>
          <dl className="calibration-readings" aria-label="카메라별 체커보드 교점 검출">
            {progress.cameras.map(({slot, corners}) => {
              const measured = progress.stage !== "waiting" && progress.stage !== "sync" && corners != null && corners >= 0;
              return <div key={slot}><dt>CAM {String(slot).padStart(2, "0")}</dt>
                <dd className={measured && corners === 48 ? "complete" : undefined}>
                  {measured ? `교점 ${corners}/48` : "교점 확인 대기"}
                </dd></div>;
            })}
          </dl>
          <span className="calibration-timing">영상 수신 시차 {progress.skew_ms == null ? "확인 대기" : `${progress.skew_ms.toFixed(1)} ms`}
            {" · "}허용 {progress.limit_ms} ms
            {progress.check_limit_hz && <> · 보정판 검사 최대 {progress.check_limit_hz}회/초</>}</span>
        </>}
      </div>}
      {error && !selection && <div role="alert" className="studio-error-banner">{error}</div>}
      {selection && source && createPortal(
        <div className="stereo-picker" role="dialog" aria-modal="true" aria-label="인식한 상자 확인"
          onKeyDown={e => { if (e.key === "Escape" && !busy) void act("stop"); }}>
          <div className="stereo-picker-body">
            <strong>인식한 상자 확인</strong>
            <label>인식 시점 <select value={sourceSlot} disabled={busy} onChange={e => selectView(selection.sources.find(v => v.slot === +e.target.value)!)}>
              {selection.sources.map(v => <option key={v.slot} value={v.slot}>CAM 0{v.slot} · 후보 {v.candidates.length}개</option>)}</select></label>
            <span>{points.length === 4 ? candidate === 0 && sourceSlot === selection.source_slot && selection.verified ? "세 시점에서 상자 모서리가 일치합니다." : "표시한 네 점이 상자의 정사각형 앞면인지 확인하세요."
              : `앞면의 왼쪽 위부터 시계 방향으로 네 점을 선택하세요. (${points.length}/4)`}</span>
            <div className="stereo-picker-image" onClick={e => {
              if (points.length >= 4 || busy) return;
              const r = e.currentTarget.getBoundingClientRect();
              setCandidate(-1); setPoints([...points, [(e.clientX-r.left)/r.width, (e.clientY-r.top)/r.height]]);
            }}>
              <img src={source.image} alt={`상자 앞면을 확인할 카메라 ${sourceSlot} 정지 영상`} draggable={false} />
              {points.length === 4 && <svg className="face-outline" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
                <polygon points={points.map(p => p.join(",")).join(" ")} /></svg>}
              {points.map(([x,y],i) => <b key={i} style={{left: x*100+"%", top: y*100+"%"}}>{i+1}</b>)}
            </div>
            <div className="stereo-picker-actions">
              <UtilityAction autoFocus disabled={busy} onClick={() => void act("stop")}>취소</UtilityAction>
              {source.candidates.length > 1 && <UtilityAction disabled={busy} onClick={() => {
                const next = (candidate + 1) % source.candidates.length;
                setCandidate(next); setPoints(source.candidates[next]);
              }}>다른 후보</UtilityAction>}
              <UtilityAction disabled={busy || !points.length} onClick={() => {setCandidate(-1); setPoints([]);}}>직접 지정</UtilityAction>
              {calibrated ? <UtilityAction variant="solid" disabled={busy || points.length !== 4} onClick={() => void act("start")}>추적 시작</UtilityAction>
                : <UtilityAction variant="solid" disabled={busy} onClick={() => void act("calibrate")}>세 카메라 보정 시작</UtilityAction>}
            </div>
            {!calibrated && <small>이 배치의 3차원 자세를 측정하려면 세 카메라를 먼저 보정해야 합니다. 보정 후 상자를 다시 인식하세요.</small>}
            {calibrated && <details><summary>인식 옵션</summary><label><input type="checkbox" checked={useSam} disabled={busy} onChange={e => setUseSam(e.target.checked)}/> SAM 2 윤곽 사용</label></details>}
            {error && <span role="alert">{error}</span>}
          </div>
        </div>, document.body
      )}
    </section>
  );
}
