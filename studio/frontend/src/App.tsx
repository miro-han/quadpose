import React, { useEffect, useMemo, useRef, useState } from "react";
import { Ellipsis, Minus, Palette, Square, X } from "lucide-react";
import { AppearancePanel, CompactAction, CompactPill, CompactSegmented, DesignSystemProvider, IconAction, MaterialSurface, StatusPill, UtilityShell,
  WorkspaceShell, createNativeShellAdapter } from "./ui";
import { rpc } from "./api";
import { CameraStudioView } from "./views/CameraStudioView";
import { SamTrackingView } from "./views/SamTrackingView";
import { PipelineView } from "./views/PipelineView";
import { MotionAnalysisView } from "./views/MotionAnalysisView";

type TabId = "cameras" | "analysis" | "tracking" | "pipeline";
type SystemInfo = {default_recordings_dir: string; compute?: {cuda: boolean}};
const workspaces = [{value:"cameras", label:"실시간 추적"}, {value:"analysis", label:"촬영 결과"}] as const;

function StudioShell() {
  const [analysisFolder, setAnalysisFolder] = useState(() => new URLSearchParams(window.location.search).get("take") ?? "");
  const [tab, setTab] = useState<TabId>(analysisFolder ? "analysis" : "cameras");
  const [appearanceOpen, setAppearanceOpen] = useState(false);
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const tools = useRef<HTMLDetailsElement>(null);
  const nativeShell = useMemo(() => createNativeShellAdapter(), []);

  useEffect(() => {
    rpc<SystemInfo>("system.info").then(setSystem).catch(() => {});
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

  const upperBar = <header className="studio-topbar workbench-topbar"
    onMouseDown={e => { if (!(e.target as HTMLElement).closest("button,summary,details,nav")) nativeShell.handleTitlebarMouseDown(e); }}>
    <div className="studio-brand"><MaterialSurface profile="compact" radius={9} className="studio-brand-mark" aria-hidden="true"><span>QP</span></MaterialSurface>
      <strong className="studio-brand-title">QuadPose Studio</strong></div>
    <nav className="studio-topbar-nav" aria-label="작업 화면" onClick={e => {
      if (!e.detail || !(e.target instanceof Element)) return;
      const tab = e.target.closest("#workspace-tab-analysis");
      if (tab) requestAnimationFrame(() => {
        if (document.activeElement === tab) document.querySelector<HTMLElement>(".result-workspace")?.focus({preventScroll: true});
      });
    }}>
      <CompactSegmented<TabId> value={tab} options={workspaces} onChange={navigate} ariaLabel="작업 화면 선택" panelIdPrefix="workspace"/>
    </nav>
    <div className="studio-topbar-right">
      {system?.compute && <StatusPill className="compute-status" label={system.compute.cuda ? "CUDA GPU" : "CPU"} tone={system.compute.cuda ? "success" : "neutral"}/>}
      <CompactAction iconOnly icon={<Palette size={14}/>} label="화면 설정" active={appearanceOpen} onClick={() => setAppearanceOpen(true)}/>
      <details className="demo-tools" ref={tools} onKeyDown={e => {
        if (e.key === "Escape" && tools.current) {
          tools.current.open = false;
          tools.current.querySelector("summary")?.focus();
        }
      }}>
        <summary aria-label="고급 도구" title="고급 도구" data-active={tab === "tracking" || tab === "pipeline"}><Ellipsis size={19}/></summary>
        <div className="demo-tools-menu">
          <button aria-current={tab === "tracking" ? "page" : undefined} onClick={() => navigate("tracking")}>녹화 영상 분할</button>
          <button aria-current={tab === "pipeline" ? "page" : undefined} onClick={() => navigate("pipeline")}>오프라인 분석·검증</button>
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
      <div className="workspace-panel" role="tabpanel" id="workspace-cameras" aria-labelledby="workspace-tab-cameras" hidden={tab !== "cameras"}>
        {tab === "cameras" && <CameraStudioView defaultRecordingsDir={system?.default_recordings_dir ?? ""}
          onAnalyze={folder => { setAnalysisFolder(folder); navigate("analysis"); }}/>}
      </div>
      <div className="workspace-panel" role="tabpanel" id="workspace-analysis" aria-labelledby="workspace-tab-analysis" hidden={tab !== "analysis"}>
        {tab === "analysis" && <MotionAnalysisView initialFolder={analysisFolder} onCapture={() => navigate("cameras")}/>}
      </div>
      {tab === "tracking" && <SamTrackingView/>}
      {tab === "pipeline" && <PipelineView/>}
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
