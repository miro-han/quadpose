import React, { useCallback, useEffect, useState } from "react";
import {
  Camera,
  FolderOpen,
  Plug,
  PlugZap,
  RefreshCw,
  Square,
  Video,
} from "lucide-react";
import {
  CompactAction,
  CompactSelector,
  MaterialSurface,
  StatusPill,
  UtilityAction,
  UtilityInput,
} from "../ui";
import { API_BASE, cameraStreamUrl, rpc } from "../api";
import { Activity, ExternalLink, Focus } from "lucide-react";
import { AxisLegend, MotionChart } from "./MotionChart";
import { StereoControls, type StereoStatus } from "./StereoControls";

interface CameraDevice {
  key: string;
  index: number;
  name: string;
  backend: number;
}

interface SlotStatus {
  slot: number;
  connected: boolean;
  has_frame?: boolean;
  status: string;
  error: string;
  fps: number;
  size_px: [number, number] | null;
  stalled: boolean;
  written: number;
  dropped: number;
  device_name: string;
  device_key?: string;
}

interface CameraStatusPayload {
  connected: boolean;
  slots: SlotStatus[];
  stereo: StereoStatus | null;
  recording: {
    active: boolean;
    ready: boolean;
    elapsed_s: number;
    folder: string;
    folder_name: string;
    total_written: number;
    total_dropped: number;
    error: string;
    done: boolean;
    motion_status: string;
    has_motion: boolean;
  };
}

const BACKEND_OPTIONS = [
  { value: "DirectShow", label: "DirectShow" },
  { value: "MSMF", label: "MSMF" },
];

const RES_OPTIONS = [
  { value: "640x480", label: "640 × 480" },
  { value: "1280x720", label: "1280 × 720" },
  { value: "1920x1080", label: "1920 × 1080" },
];

const FPS_OPTIONS = [
  { value: "15", label: "15 FPS" },
  { value: "30", label: "30 FPS" },
];

const CAMERA_ROLES = ["좌표 기준", "스테레오 쌍", "추가 시점", "추가 시점"];

export function CameraStudioView({
  defaultRecordingsDir, onAnalyze,
}: {
  defaultRecordingsDir: string;
  onAnalyze: (folder: string) => void;
}) {
  const [backend, setBackend] = useState("DirectShow");
  const [resolution, setResolution] = useState("1280x720");
  const [fps, setFps] = useState("30");
  const [devices, setDevices] = useState<CameraDevice[]>([]);
  const [slotSelection, setSlotSelection] = useState<Record<number, string>>({
    1: "none",
    2: "none",
    3: "none",
    4: "none",
  });
  const [status, setStatus] = useState<CameraStatusPayload | null>(null);
  const [saveDir, setSaveDir] = useState(defaultRecordingsDir);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [statusError, setStatusError] = useState("");
  const [streamBust, setStreamBust] = useState(0);
  const [extraSlots, setExtraSlots] = useState(false);

  useEffect(() => {
    if (defaultRecordingsDir && !saveDir) {
      setSaveDir(defaultRecordingsDir);
    }
  }, [defaultRecordingsDir, saveDir]);

  const scan = useCallback(
    async (targetBackend = backend) => {
      setBusy(true);
      setError("");
      try {
        const res = await rpc<{ devices: CameraDevice[] }>("camera.scan", {
          backend: targetBackend,
        });
        setDevices(res.devices);
        if (res.devices.length > 2) setExtraSlots(true);
        const preferred = res.devices.filter(
          (d) =>
            !["ativ", "integrated", "built-in", "virtual", "obs"].some((kw) =>
              d.name.toLowerCase().includes(kw),
            ),
        );
        const list = preferred.length > 0 ? preferred : res.devices;
        setSlotSelection({
          1: list[0]?.key ?? "none",
          2: list[1]?.key ?? "none",
          3: list[2]?.key ?? "none",
          4: list[3]?.key ?? "none",
        });
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setBusy(false);
      }
    },
    [backend],
  );

  const pollStatus = useCallback(async () => {
    try {
      const s = await rpc<CameraStatusPayload>("camera.status");
      setStatus(s);
      setStatusError("");
    } catch {
      setStatus(null);
      setStatusError("Studio 연결을 확인하는 중입니다. 수신이 복구되면 영상을 다시 표시합니다.");
    }
  }, []);

  useEffect(() => {
    void scan(backend);
    void pollStatus();
  }, []);

  useEffect(() => {
    const timer = window.setInterval(() => {
      void pollStatus();
    }, 600);
    return () => window.clearInterval(timer);
  }, [pollStatus]);

  const toggleConnection = async () => {
    setBusy(true);
    setError("");
    try {
      if (status?.connected) {
        const s = await rpc<CameraStatusPayload>("camera.disconnect");
        setStatus(s);
      } else {
        const s = await rpc<CameraStatusPayload>("camera.connect", {
          slots: slotSelection,
          resolution,
          fps: Number(fps),
        });
        setStatus(s);
        setStreamBust(Date.now());
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const toggleRecording = async () => {
    setBusy(true);
    setError("");
    try {
      if (status?.recording.active) {
        const s = await rpc<CameraStatusPayload>("camera.record_stop");
        setStatus(s);
      } else {
        const s = await rpc<CameraStatusPayload>("camera.record_start", {
          directory: saveDir,
          fps: Number(fps),
          note,
        });
        setStatus(s);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const openFolder = async () => {
    try {
      await rpc("system.open_folder", {
        path: status?.recording.folder || saveDir,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const deviceOptions = [
    { value: "none", label: "사용 안 함" },
    ...devices.map((d) => ({ value: d.key, label: d.key })),
  ];

  const isConnected = Boolean(status?.connected);
  const isRecording = Boolean(status?.recording.active);
  const tracking = status?.stereo?.phase === "tracking";
  const history = status?.stereo?.history ?? [];
  const showFour = extraSlots || Boolean(status?.slots.slice(2).some(slot => slot.connected));

  return (
    <div className="studio-main capture-main">
      <header className="capture-title"><div><h1>실시간 촬영</h1><p>카메라 1·2 연결 → 보정 → 상자 앞면 선택 → 영상·자세 녹화</p></div>
        <button className="capture-link" onClick={() => onAnalyze("")}><Activity size={16}/>촬영 분석 열기</button></header>
      {(error || statusError) && <div role="alert" className="studio-error-banner">{error || statusError}</div>}

      <div className="studio-split">
        <div className={"camera-grid capture-grid" + (showFour ? " four-slots" : "")}>
          {(showFour ? [1, 2, 3, 4] : [1, 2]).map((slot) => {
            const slotInfo = status?.slots.find((s) => s.slot === slot);
            const connected = Boolean(slotInfo?.connected);
            const tone = slotInfo?.error
              ? "danger"
              : slotInfo?.stalled || (connected && !slotInfo?.has_frame)
                ? "warning"
                : connected
                  ? "success"
                  : "neutral";

            return (
              <MaterialSurface key={slot} className="camera-card">
                <div className="camera-card-head">
                  <div className="camera-card-title-group">
                    <Camera size={13} style={{ flexShrink: 0, color: "var(--miro-muted)" }} />
                    <strong style={{ fontSize: "var(--miro-type-small)", whiteSpace: "nowrap" }}>
                      CAM 0{slot}
                    </strong>
                    <span className="camera-role-label">{CAMERA_ROLES[slot - 1]}</span>
                    <CompactSelector
                      ariaLabel={`Camera ${slot} device`}
                      value={connected && slotInfo?.device_key ? slotInfo.device_key : slotSelection[slot] ?? "none"}
                      options={deviceOptions}
                      disabled={busy || isConnected}
                      className="camera-inline-selector"
                      onChange={(val) =>
                        setSlotSelection((prev) => ({ ...prev, [slot]: val }))
                      }
                    />
                  </div>
                  <StatusPill
                    label={
                      connected
                        ? `${slotInfo?.status} · ${slotInfo?.fps.toFixed(1)} fps`
                        : "대기"
                    }
                    tone={tone}
                  />
                </div>

                <div className="camera-viewport">
                  {connected && slotInfo?.has_frame && !slotInfo.error && !slotInfo.stalled ? (
                    <img
                      src={cameraStreamUrl(slot, streamBust)}
                      alt={`Camera ${slot} live preview`}
                    />
                  ) : connected && slotInfo?.error ? (
                    <div className="camera-placeholder error">
                      <b>연결 실패</b>: {slotInfo.error}
                      <br />
                      <span style={{ fontSize: "var(--miro-type-meta)", opacity: 0.85 }}>
                        각 카메라가 단독으로 작동한다면 USB 대역폭과 다른 앱의 점유 상태를 확인하세요.
                      </span>
                    </div>
                  ) : connected ? (
                    <div className="camera-placeholder">
                      {slotInfo?.stalled ? "새 프레임 수신 대기" : "카메라 초기화 중…"} ({slotInfo?.status || "연결 중"})
                    </div>
                  ) : (
                    <div className="camera-placeholder">
                      장치를 선택한 뒤 우측에서 <b>선택 카메라 켜기</b>를 누르세요.
                    </div>
                  )}
                </div>

                <div className="camera-meta-row">
                  <span>
                    {slotInfo?.size_px
                      ? `${slotInfo.size_px[0]}×${slotInfo.size_px[1]}`
                      : "해상도 미확인"}
                  </span>
                  <span>
                    {slotInfo?.error
                      ? "오류"
                      : isRecording
                        ? `저장 ${slotInfo?.written ?? 0} / 누락 ${slotInfo?.dropped ?? 0}`
                        : slotInfo?.device_name || "미연결"}
                  </span>
                </div>
              </MaterialSurface>
            );
          })}
          <section className="live-output motion-card">
            <header className="motion-head"><h2><Focus/>실시간 추적 영상</h2>
              {tracking && <a href={API_BASE + "/api/stereo/stream"} target="_blank" rel="noreferrer">송출 열기 <ExternalLink size={13}/></a>}</header>
            {tracking ? <>
              <img className="live-overlay" src={API_BASE + "/api/stereo/stream"} alt="양쪽 카메라에서 추적한 상자 모서리"/>
              <span className="live-caption">{status?.stereo?.pose ? "초록색 선은 양쪽 영상에서 추적기가 확인한 모서리입니다." : status?.stereo?.message}</span>
            </> : <div className="live-wait"><Focus/><strong>추적 시작 대기</strong>
              <span>{status?.stereo?.message || "카메라 1·2를 연결하고 두 영상에서 같은 상자를 확인하세요."}</span></div>}
            {history.length > 0 && <><div className="live-chart-label"><strong>실시간 변위 · mm</strong><AxisLegend/></div>
              <MotionChart rows={history} start={history[0].t} end={history.at(-1)!.t}/></>}
          </section>
        </div>

        <MaterialSurface className="studio-sidebar">
          <div className="sidebar-section">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span className="studio-label">장치 및 캡처</span>
              <StatusPill label={`${devices.length}대 감지`} tone={devices.length > 0 ? "success" : "neutral"} />
            </div>
            <CompactAction
              icon={<RefreshCw size={13} />}
              label="카메라 새로 찾기"
              disabled={busy || isConnected}
              className="sidebar-full-btn"
              onClick={() => void scan(backend)}
            />
            <label className="extra-slots"><input type="checkbox" checked={showFour} disabled={isConnected}
              onChange={e => setExtraSlots(e.target.checked)}/>카메라 3·4 슬롯 표시</label>
            <div className="studio-field">
              <span className="studio-label">백엔드</span>
              <CompactSelector
                ariaLabel="Capture Backend"
                value={backend}
                options={BACKEND_OPTIONS}
                disabled={busy || isConnected}
                className="sidebar-full-selector"
                onChange={(val) => {
                  setBackend(val);
                  void scan(val);
                }}
              />
            </div>
            <div className="sidebar-row-2">
              <div className="studio-field">
                <span className="studio-label">해상도</span>
                <CompactSelector
                  ariaLabel="Resolution"
                  value={resolution}
                  options={RES_OPTIONS}
                  disabled={busy || isConnected}
                  className="sidebar-full-selector"
                  onChange={setResolution}
                />
              </div>
              <div className="studio-field">
                <span className="studio-label">프레임</span>
                <CompactSelector
                  ariaLabel="FPS"
                  value={fps}
                  options={FPS_OPTIONS}
                  disabled={busy || isConnected}
                  className="sidebar-full-selector"
                  onChange={setFps}
                />
              </div>
            </div>
          </div>

          <hr className="sidebar-divider" />

          <div className="sidebar-section">
            <span className="studio-label">제어</span>
            <UtilityAction
              variant={isConnected ? "danger" : "solid"}
              icon={isConnected ? <PlugZap size={14} /> : <Plug size={14} />}
              disabled={busy || isRecording || !status}
              className="sidebar-full-btn"
              onClick={() => void toggleConnection()}
            >
              {isConnected ? "카메라 연결 해제" : "선택 카메라 켜기"}
            </UtilityAction>
            <UtilityAction
              variant={isRecording ? "danger" : "solid"}
              icon={isRecording ? <Square size={14} /> : <Video size={14} />}
              disabled={busy || (!isRecording && !status?.recording.ready)}
              className="sidebar-full-btn"
              onClick={() => void toggleRecording()}
            >
              {isRecording ? "전체 녹화 중지" : tracking ? "영상·자세 녹화 시작" : "원본 영상만 녹화"}
            </UtilityAction>
            {isRecording ? (
              <StatusPill
                label={`REC ${status?.recording.elapsed_s.toFixed(1)}s · ${status?.recording.total_written}f`}
                tone="danger"
              />
            ) : status?.recording.done && status.recording.folder_name ? (
              <StatusPill
                label={`저장 완료 · ${status.recording.folder_name}`}
                tone="success"
              />
            ) : null}
            {status?.recording.motion_status && <span role="status">{status.recording.motion_status}</span>}
            {status?.recording.has_motion && <UtilityAction icon={<Activity size={14}/>}
              onClick={() => onAnalyze(status.recording.folder_name)}>이 촬영의 좌표 분석</UtilityAction>}
          </div>

          <hr className="sidebar-divider" />

          {status?.stereo && <>
            <StereoControls stereo={status.stereo}
              ready={status.slots.slice(0,2).every(s => s.has_frame && !s.stalled && !s.error)}
              recording={isRecording} refresh={pollStatus} />
            <hr className="sidebar-divider" />
          </>}

          <div className="sidebar-section" style={{ marginTop: "auto" }}>
            <div className="studio-field">
              <span className="studio-label">저장 폴더</span>
              <UtilityInput
                value={saveDir}
                onChange={(e) => setSaveDir(e.target.value)}
                disabled={isRecording}
              />
            </div>
            <div className="studio-field">
              <span className="studio-label">촬영 메모</span>
              <UtilityInput
                value={note}
                placeholder="예: 상단 (-,+,+) 손 가림 테스트"
                onChange={(e) => setNote(e.target.value)}
                disabled={isRecording}
              />
            </div>
            <CompactAction
              icon={<FolderOpen size={13} />}
              label="저장 폴더 열기"
              className="sidebar-full-btn"
              onClick={() => void openFolder()}
            />
          </div>
        </MaterialSurface>
      </div>
    </div>
  );
}
