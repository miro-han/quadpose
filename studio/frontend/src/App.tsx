import React, { useEffect, useMemo, useRef, useState } from "react";
import { Ellipsis, Minus, Square, X } from "lucide-react";
import { AppearancePanel, CompactPill, DesignSystemProvider, IconAction, UtilityShell,
  WorkspaceShell, createNativeShellAdapter } from "./ui";
import { rpc } from "./api";
import { CameraStudioView } from "./views/CameraStudioView";
import { SamTrackingView } from "./views/SamTrackingView";
import { PipelineView } from "./views/PipelineView";
import { MotionAnalysisView } from "./views/MotionAnalysisView";

type TabId = "cameras" | "analysis" | "tracking" | "pipeline";

function StudioShell() {
  const [analysisFolder, setAnalysisFolder] = useState(() => new URLSearchParams(window.location.search).get("take") ?? "");
  const [tab, setTab] = useState<TabId>(analysisFolder ? "analysis" : "cameras");
  const [appearanceOpen, setAppearanceOpen] = useState(false);
  const [recordingsDir, setRecordingsDir] = useState("");
  const tools = useRef<HTMLDetailsElement>(null);
  const nativeShell = useMemo(() => createNativeShellAdapter(), []);

  useEffect(() => {
    rpc<{ default_recordings_dir: string }>("system.info")
      .then(info => setRecordingsDir(info.default_recordings_dir)).catch(() => {});
    function closeOutside(event: PointerEvent) {
      if (tools.current && !tools.current.contains(event.target as Node)) tools.current.open = false;
    }
    document.addEventListener("pointerdown", closeOutside);
    return () => document.removeEventListener("pointerdown", closeOutside);
  }, []);

  function navigate(next: TabId) {
    if (tools.current) tools.current.open = false;
    setTab(next);
  }

  const upperBar = <header className="studio-topbar demo-topbar"
    onMouseDown={e => { if (!(e.target as HTMLElement).closest("button,summary,details,nav")) nativeShell.handleTitlebarMouseDown(e); }}>
    <div className="studio-brand"><span className="studio-brand-mark qp-mark" aria-hidden="true">QP</span>
      <strong className="studio-brand-title">QuadPose Studio</strong></div>
    <nav className="demo-nav" aria-label="시연 화면">
      <button aria-current={tab === "cameras" ? "page" : undefined} onClick={() => navigate("cameras")}>실시간 추적</button>
      <button aria-current={tab === "analysis" ? "page" : undefined} onClick={() => navigate("analysis")}>촬영 결과</button>
    </nav>
    <div className="studio-topbar-right">
      <details className="demo-tools" ref={tools} onKeyDown={e => {
        if (e.key === "Escape" && tools.current) {
          tools.current.open = false;
          tools.current.querySelector("summary")?.focus();
        }
      }}>
        <summary aria-label="기타 도구"><Ellipsis size={19}/></summary>
        <div className="demo-tools-menu">
          <button onClick={() => navigate("tracking")}>SAM 2.1 영상 분할</button>
          <button onClick={() => navigate("pipeline")}>세션 · Pose 파이프라인</button>
          <button onClick={() => { if (tools.current) tools.current.open = false; setAppearanceOpen(true); }}>화면 설정</button>
        </div>
      </details>
      {nativeShell.isNative && <CompactPill>
        <IconAction label="최소화" onClick={() => void nativeShell.minimize()}><Minus size={14}/></IconAction>
        <IconAction label="최대화" onClick={() => void nativeShell.toggleMaximize()}><Square size={13}/></IconAction>
        <IconAction label="닫기" onClick={() => void nativeShell.close()}><X size={14}/></IconAction>
      </CompactPill>}
    </div>
  </header>;

  return <>
    <WorkspaceShell variant="band" upperBar={upperBar}>
      {tab === "cameras" ? <CameraStudioView defaultRecordingsDir={recordingsDir}
        onAnalyze={folder => { setAnalysisFolder(folder); navigate("analysis"); }}/>
        : tab === "analysis" ? <MotionAnalysisView initialFolder={analysisFolder} onCapture={() => navigate("cameras")}/>
        : tab === "tracking" ? <SamTrackingView/> : <PipelineView/>}
    </WorkspaceShell>
    <UtilityShell open={appearanceOpen} onClose={() => setAppearanceOpen(false)} title="화면 설정"><AppearancePanel/></UtilityShell>
  </>;
}

export function App() {
  return <DesignSystemProvider initialAppearance={{ theme: "dark", surfaceStyle: "liquid",
    opticalEffects: true, reduceMotion: false, uiScale: 1.0, density: "compact" }} syncDocumentRoot>
    <StudioShell/>
  </DesignSystemProvider>;
}
