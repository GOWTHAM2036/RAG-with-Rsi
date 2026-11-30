import { Suspense, lazy, useCallback, useEffect, useMemo, useState } from "react";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import {
  Bell,
  ChevronRight,
  GitBranch,
  Menu,
  MessageSquare,
  MessageSquarePlus,
  Moon,
  Network,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Search,
  Sliders,
  Sun,
  Trash2,
  Workflow,
  X,
} from "lucide-react";
import { DEMO_DATASET, DEMO_PROVENANCE_GRAPH, api, toRagResponse } from "./api";
import { CommandCenter } from "./components/CommandCenter";
import { KnowledgeExplorer } from "./components/KnowledgeExplorer";
import { PipelineExplorer } from "./components/PipelineExplorer";
import { PlannedPageView } from "./components/PlannedPageView";
import { RSIEvolutionTree } from "./components/RSIEvolutionTree";
import { CommandPalette } from "./components/shell/CommandPalette";
import { ShellDrawer } from "./components/shell/ShellDrawers";
import { EvoRagLogo, SkeletonBlock } from "./components/ui/Primitives";
import { DEMO_DOCUMENTS } from "./data/demoCorpus";
import { theme, type ColorThemeMode } from "./theme";
import type {
  AppearanceSettings,
  ConfigurationVersion,
  ConversationThread,
  CrossViewNavigationTarget,
  DemoRecordedRun,
  DocumentInfo,
  InspectorPayload,
  ModelAvailability,
  NavTabId,
  NotificationItem,
  PlannedTabId,
  PromotionRecommendation,
  ProvenanceGraphResponse,
  RAGResponse,
  WorkspaceMode,
} from "./types";

const RAGPlayground = lazy(() =>
  import("./components/RAGPlayground").then((m) => ({ default: m.RAGPlayground }))
);
const DocumentManagement = lazy(() =>
  import("./components/DocumentManagement").then((m) => ({ default: m.DocumentManagement }))
);
const RetrievalLab = lazy(() =>
  import("./components/RetrievalLab").then((m) => ({ default: m.RetrievalLab }))
);

interface SidebarNavItem {
  id: NavTabId;
  label: string;
  icon: typeof MessageSquare;
}

const SIDEBAR_ITEMS: SidebarNavItem[] = [
  { id: "command", label: "Chat", icon: MessageSquare },
  { id: "explorer", label: "Knowledge Explorer", icon: Network },
  { id: "pipeline", label: "Pipeline Explorer", icon: Workflow },
  { id: "rsi", label: "RSI Evolution", icon: GitBranch },
];

const ROUTE_LABELS: Record<NavTabId, { label: string; planned?: boolean }> = {
  command: { label: "Chat" },
  explorer: { label: "Knowledge Explorer" },
  pipeline: { label: "Pipeline Explorer" },
  rsi: { label: "RSI Evolution" },
  playground: { label: "RAG Playground" },
  documents: { label: "Document Management" },
  retrieval: { label: "Retrieval Lab" },
  evaluation: { label: "Evaluation Arena", planned: true },
  reflection: { label: "Reflection Lab", planned: true },
  experiments: { label: "Experiment Lab", planned: true },
  models: { label: "Model Manager", planned: true },
  monitor: { label: "System Monitor", planned: true },
  traces: { label: "Execution Traces", planned: true },
  settings: { label: "Settings", planned: true },
};

const EMPTY_LIVE_GRAPH: ProvenanceGraphResponse = {
  nodes: [],
  edges: [],
  total_nodes: 0,
  total_edges: 0,
  truncated: false,
  is_demo: false,
};

const CONVERSATIONS_STORAGE_KEY = "evorag-conversations-v1";

function loadInitialConversationThreads(initialRun: DemoRecordedRun | null): ConversationThread[] {
  if (typeof window !== "undefined") {
    try {
      const raw = window.localStorage?.getItem(CONVERSATIONS_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as ConversationThread[];
        if (Array.isArray(parsed) && parsed.length > 0) {
          return parsed;
        }
      }
    } catch {
      // ignore corrupted storage
    }
  }

  if (initialRun) {
    const now = new Date().toISOString();
    return [
      {
        id: `thread-${initialRun.id}`,
        title: initialRun.query,
        createdAt: now,
        isDemo: true,
        messages: [
          {
            id: `msg-u-${initialRun.id}`,
            role: "user",
            content: initialRun.query,
            timestamp: now,
            isDemo: true,
          },
          {
            id: `msg-a-${initialRun.id}`,
            role: "assistant",
            content: initialRun.answer,
            timestamp: now,
            isDemo: true,
            response: toRagResponse(initialRun),
          },
        ],
      },
    ];
  }

  return [
    {
      id: "thread-default",
      title: "New research session",
      createdAt: new Date().toISOString(),
      messages: [],
    },
  ];
}

export function App() {
  const [tab, setTab] = useState<NavTabId>("command");
  const [workspaceMode, setWorkspaceMode] = useState<WorkspaceMode>("live");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [systemPopoverOpen, setSystemPopoverOpen] = useState(false);
  const [colorTheme, setColorTheme] = useState<ColorThemeMode>(() => {
    if (typeof window === "undefined") return "light";
    const saved = window.localStorage?.getItem("evorag-color-theme");
    return saved === "dark" ? "dark" : "light";
  });
  const [activeDrawer, setActiveDrawer] = useState<
    "notifications" | "inspector" | "appearance" | null
  >(null);

  useEffect(() => {
    if (typeof document !== "undefined") {
      document.documentElement.setAttribute("data-theme", colorTheme);
    }
    if (typeof window !== "undefined") {
      window.localStorage?.setItem("evorag-color-theme", colorTheme);
    }
  }, [colorTheme]);

  const [backendOnline, setBackendOnline] = useState(false);
  const [liveGraph, setLiveGraph] = useState<ProvenanceGraphResponse>(EMPTY_LIVE_GRAPH);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [models, setModels] = useState<ModelAvailability | null>(null);
  const [readyStatus, setReadyStatus] = useState<Record<string, unknown> | null>(null);
  const [ragStatus, setRagStatus] = useState<Record<string, unknown> | null>(null);
  const [reflectionStatus, setReflectionStatus] = useState<Record<string, unknown> | null>(null);
  const [rsiStatus, setRsiStatus] = useState<Record<string, unknown> | null>(null);
  const [versions, setVersions] = useState<ConfigurationVersion[]>([]);
  const [recommendations, setRecommendations] = useState<PromotionRecommendation[]>([]);
  const [highlightedChunks, setHighlightedChunks] = useState<string[]>([]);
  const [activeQuery, setActiveQuery] = useState<string | null>(null);
  const [lastEvents, setLastEvents] = useState<string[]>([]);
  const [inspector, setInspector] = useState<InspectorPayload | null>(null);
  const [docNavTarget, setDocNavTarget] = useState<CrossViewNavigationTarget | null>(null);
  const [explorerFocusNodeId, setExplorerFocusNodeId] = useState<string | null>(null);

  const [selectedRunId, setSelectedRunId] = useState<string>(
    DEMO_DATASET.runs[0]?.id ?? ""
  );

  const selectedRun = useMemo(
    () =>
      DEMO_DATASET.runs.find((r) => r.id === selectedRunId) ??
      DEMO_DATASET.runs[0] ??
      null,
    [selectedRunId]
  );

  const [threads, setThreads] = useState<ConversationThread[]>(() =>
    loadInitialConversationThreads(DEMO_DATASET.runs[0] ?? null)
  );
  const [activeThreadId, setActiveThreadId] = useState<string>(() => threads[0]?.id ?? "");
  const [queuedDemoRun, setQueuedDemoRun] = useState<DemoRecordedRun | null>(null);

  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      window.localStorage?.setItem(
        CONVERSATIONS_STORAGE_KEY,
        JSON.stringify(threads.slice(0, 20))
      );
    } catch {
      // ignore quota errors
    }
  }, [threads]);

  const handleCreateNewChat = () => {
    const id = `thread-${Date.now()}`;
    const next: ConversationThread = {
      id,
      title: "New research session",
      createdAt: new Date().toISOString(),
      messages: [],
    };
    setThreads((prev) => [next, ...prev]);
    setActiveThreadId(id);
    setTab("command");
    setMobileNavOpen(false);
  };

  const handleDeleteThread = (threadId: string) => {
    setThreads((prev) => {
      const next = prev.filter((t) => t.id !== threadId);
      if (next.length === 0) {
        const fresh: ConversationThread = {
          id: `thread-${Date.now()}`,
          title: "New research session",
          createdAt: new Date().toISOString(),
          messages: [],
        };
        setActiveThreadId(fresh.id);
        return [fresh];
      }
      if (threadId === activeThreadId) {
        setActiveThreadId(next[0].id);
      }
      return next;
    });
  };

  const [appearance, setAppearance] = useState<AppearanceSettings>(() => ({
    reducedMotion:
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches,
    lowPerfMode: false,
    progressiveLabels: true,
    ambientGlow: false,
  }));

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if (e.key === "Escape") {
        setPaletteOpen(false);
        setActiveDrawer(null);
        setMobileNavOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const refreshLiveState = useCallback(async () => {
    try {
      await api.health();
      const [g, docs, mdl, rd, rs, rfs, rsis, vers, recs] = await Promise.all([
        api.provenanceGraph(250),
        api.listDocuments(50, 0).catch(() => []),
        api.modelsStatus().catch(() => null),
        api.ready().catch(() => null),
        api.ragStatus(),
        api.reflectionStatus(),
        api.rsiStatus(),
        api.rsiConfigurations(),
        api.rsiRecommendations(),
      ]);
      setBackendOnline(true);
      setWorkspaceMode("live");
      setThreads((prev) =>
        prev.every((t) => t.isDemo) ? loadInitialConversationThreads(null) : prev
      );
      setLiveGraph(g);
      setDocuments(docs);
      setModels(mdl);
      setReadyStatus(rd);
      setRagStatus(rs);
      setReflectionStatus(rfs);
      setRsiStatus(rsis);
      setVersions(vers);
      setRecommendations(recs);
    } catch {
      setBackendOnline(false);
      setWorkspaceMode("demo");
      setLiveGraph(EMPTY_LIVE_GRAPH);
      setDocuments([]);
      setModels(null);
    }
  }, []);

  useEffect(() => {
    void refreshLiveState();
  }, [refreshLiveState]);

  const activeGraph =
    backendOnline && workspaceMode === "live" ? liveGraph : DEMO_PROVENANCE_GRAPH;

  const notifications = useMemo<NotificationItem[]>(
    () => [
      {
        id: "n-conn",
        title: backendOnline ? "FastAPI Backend Connected" : "Offline Demo Mode",
        detail: backendOnline
          ? "Live provenance, document ingestion, retrieval, and streaming endpoints are active."
          : "FastAPI backend is unreachable on 127.0.0.1:8000. Replaying recorded runs from the demo dataset.",
        level: backendOnline ? "info" : "warning",
        timestamp: "Session check",
        source: backendOnline ? "live" : "demo",
      },
      {
        id: "n-floor",
        title: "3 GiB RAM Admission Floor Active",
        detail:
          "Inference admission guards local RAM/VRAM so model downloads or OOM calls never occur silently.",
        level: "info",
        timestamp: "Policy",
        source: "system",
      },
    ],
    [backendOnline]
  );

  const handleQueryCompleted = (question: string, response: RAGResponse) => {
    setActiveQuery(question);
    setHighlightedChunks(response.citations.map((c) => c.chunk_id));
    setLastEvents([
      `mode=${response.effective_retrieval_mode}`,
      `outcome=${response.admission_outcome}`,
      `citations=${response.citations.length}`,
    ]);
  };

  const openDocuments = (target: CrossViewNavigationTarget) => {
    setDocNavTarget(target);
    setTab("documents");
  };

  const openExplorer = (target: CrossViewNavigationTarget) => {
    if (target.chunkId) setHighlightedChunks([target.chunkId]);
    if (target.nodeId) setExplorerFocusNodeId(target.nodeId);
    setTab("explorer");
  };

  const openPipeline = (events: string[]) => {
    if (events.length > 0) setLastEvents(events);
    setTab("pipeline");
  };

  const currentRoute = ROUTE_LABELS[tab] ?? ROUTE_LABELS.command;
  const activeConfigVersion = String(rsiStatus?.active_version_id ?? "v3_evolved");
  const rsiCycles = String(rsiStatus?.cycles_completed ?? DEMO_DATASET.rsi_cycle_history.length);

  return (
    <MotionConfig reducedMotion={appearance.reducedMotion ? "always" : "user"}>
      <div
      data-theme={colorTheme}
      style={
        {
          backgroundColor: "var(--evorag-canvas)",
          color: "var(--evorag-text-primary)",
          fontFamily: theme.typography.fontSans,
        } as React.CSSProperties
      }
      className={`flex h-[100dvh] w-full overflow-hidden ${
        appearance.reducedMotion ? "reduced-motion" : ""
      }`}
    >
      {mobileNavOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/40 md:hidden"
          onClick={() => setMobileNavOpen(false)}
        />
      )}

      {/* Unified Collapsible Sidebar */}
      <aside
        aria-label="Primary Sidebar Navigation"
        style={{
          backgroundColor: "var(--sidebar-bg)",
          borderRight: "1px solid var(--border)",
        }}
        className={`fixed inset-y-0 left-0 z-40 flex h-full shrink-0 flex-col transition-all duration-200 md:static ${
          mobileNavOpen ? "translate-x-0" : "-translate-x-full md:translate-x-0"
        } ${sidebarCollapsed ? "md:w-14" : "w-[248px]"}`}
      >
        <div
          className="flex h-12 shrink-0 items-center justify-between px-3"
          style={{ borderBottom: "1px solid var(--border)" }}
        >
          <EvoRagLogo compact={sidebarCollapsed} />
          <button
            type="button"
            onClick={() => setMobileNavOpen(false)}
            aria-label="Close mobile sidebar"
            className="rounded-[6px] p-1 md:hidden"
            style={{ color: "var(--text-secondary)" }}
          >
            <X className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => setSidebarCollapsed((c) => !c)}
            aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="hidden rounded-[6px] p-1 md:inline-flex"
            style={{ color: "var(--text-secondary)" }}
          >
            {sidebarCollapsed ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <PanelLeftClose className="h-4 w-4" />
            )}
          </button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-2.5 py-3 space-y-5">
          <nav className="space-y-1">
            {SIDEBAR_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <motion.button
                  key={item.id}
                  type="button"
                  title={item.label}
                  whileHover={{ x: 4, scale: 1.01 }}
                  whileTap={{ scale: 0.97 }}
                  transition={{ duration: 0.18, ease: "easeOut" }}
                  onClick={() => {
                    setTab(item.id);
                    setMobileNavOpen(false);
                  }}
                  style={{
                    color: active ? "#FFFFFF" : "var(--text-secondary)",
                  }}
                  className={`relative flex w-full items-center gap-2.5 rounded-[10px] px-2.5 py-2 text-[13px] transition-colors ${
                    active ? "font-medium text-white" : "font-normal"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="activeIndicator"
                      transition={{ type: "spring", stiffness: 380, damping: 30 }}
                      className="absolute inset-0 rounded-[10px] bg-gradient-to-r from-emerald-600 to-teal-700 shadow-md shadow-emerald-700/20 border border-emerald-500/30"
                    />
                  )}
                  <Icon
                    className={`relative z-10 h-4 w-4 shrink-0 ${active ? "text-white" : ""}`}
                    style={active ? undefined : { color: "var(--text-secondary)" }}
                  />
                  {!sidebarCollapsed && (
                    <span className="relative z-10 truncate">{item.label}</span>
                  )}
                </motion.button>
              );
            })}
          </nav>

          {!sidebarCollapsed && (
            <>
              <div className="space-y-2 pt-2" style={{ borderTop: "1px solid var(--border)" }}>
                <motion.button
                  type="button"
                  whileHover={{ y: -1 }}
                  whileTap={{ scale: 0.97 }}
                  transition={{ duration: 0.15 }}
                  onClick={handleCreateNewChat}
                  className="flex w-full items-center justify-center gap-1.5 rounded-[8px] px-3 py-1.5 text-[12px] font-medium transition-colors"
                  style={{
                    backgroundColor: "var(--surface)",
                    border: "1px solid var(--border)",
                    color: "var(--text-primary)",
                  }}
                >
                  <MessageSquarePlus className="h-3.5 w-3.5" style={{ color: "var(--accent-text)" }} />
                  <span>New chat</span>
                </motion.button>

                <div className="pt-1">
                  <div
                    className="px-2 pb-1 text-[11px] font-medium tracking-wide"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    Conversations
                  </div>
                  <div className="space-y-0.5">
                    <AnimatePresence initial={false}>
                      {threads.map((thread) => {
                        const isCurrent = tab === "command" && thread.id === activeThreadId;
                        return (
                          <motion.div
                            key={thread.id}
                            layout
                            initial={{ opacity: 0, height: 0 }}
                            animate={{ opacity: 1, height: "auto" }}
                            exit={{ opacity: 0, height: 0 }}
                            transition={{ duration: 0.22, ease: "easeOut" }}
                            whileHover={{ x: 2 }}
                            className="group flex items-center gap-1 overflow-hidden rounded-[8px] px-2 py-1.5 text-[12px] transition-colors"
                            style={{
                              backgroundColor: isCurrent
                                ? "var(--accent-soft)"
                                : "transparent",
                              borderLeft: isCurrent
                                ? "3px solid var(--accent)"
                                : "3px solid transparent",
                              color: isCurrent
                                ? "var(--accent-text)"
                                : "var(--text-primary)",
                              fontWeight: isCurrent ? 500 : 400,
                            }}
                          >
                            <button
                              type="button"
                              onClick={() => {
                                setActiveThreadId(thread.id);
                                setTab("command");
                                setMobileNavOpen(false);
                              }}
                              className="min-w-0 flex-1 truncate text-left"
                            >
                              {thread.title}
                            </button>
                            <motion.button
                              type="button"
                              whileTap={{ scale: 0.9 }}
                              aria-label={`Delete ${thread.title}`}
                              onClick={() => handleDeleteThread(thread.id)}
                              className="opacity-0 group-hover:opacity-100 rounded p-0.5 transition-opacity"
                              style={{ color: "var(--text-secondary)" }}
                            >
                              <Trash2 className="h-3 w-3" />
                            </motion.button>
                          </motion.div>
                        );
                      })}
                    </AnimatePresence>
                  </div>
                </div>
              </div>

              <div className="space-y-1 pt-2" style={{ borderTop: "1px solid var(--border)" }}>
                <div
                  className="px-2 pb-1 text-[11px] font-medium tracking-wide"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Recorded runs
                </div>
                {DEMO_DATASET.runs.map((run) => (
                  <button
                    key={run.id}
                    type="button"
                    onClick={() => {
                      setQueuedDemoRun(run);
                      setTab("command");
                      setMobileNavOpen(false);
                    }}
                    className="w-full rounded-[7px] px-2 py-1.5 text-left text-[12px] transition-colors hover:opacity-90"
                    style={{ color: "var(--text-primary)" }}
                  >
                    <div className="truncate">{run.query}</div>
                    <div
                      className="mt-0.5 flex items-center justify-between font-mono text-[11px]"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      <span>{run.config_version}</span>
                      <span>{run.total_latency_ms} ms</span>
                    </div>
                  </button>
                ))}
              </div>
            </>
          )}
        </div>

        {!sidebarCollapsed && (
          <div
            className="shrink-0 px-3 py-2.5 text-[11px]"
            style={{
              borderTop: "1px solid var(--border)",
              color: "var(--text-tertiary)",
            }}
          >
            Retrieval · Reflection · Evolution
          </div>
        )}
      </aside>

      {/* Main Workspace Column */}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <header
          className="relative flex h-12 shrink-0 items-center justify-between gap-2 px-4"
          style={{
            backgroundColor: "var(--surface)",
            borderBottom: "1px solid var(--border)",
          }}
        >
          <div className="flex min-w-0 items-center gap-2">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-[6px] p-1.5 md:hidden"
              style={{
                backgroundColor: "var(--surface-secondary)",
                color: "var(--text-secondary)",
              }}
            >
              <Menu className="h-4 w-4" />
            </button>

            <nav aria-label="Breadcrumb" className="flex items-center gap-1.5 text-[13px] truncate">
              <span className="hidden sm:inline" style={{ color: "var(--text-tertiary)" }}>
                EvoRAG
              </span>
              <ChevronRight
                className="hidden sm:inline h-3.5 w-3.5"
                style={{ color: "var(--text-tertiary)" }}
              />
              <span
                className="truncate font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {currentRoute.label}
              </span>
            </nav>
          </div>

          <div className="flex items-center gap-1.5">
            {/* Top-bar System Status Dot + Popover */}
            <div className="relative">
              <button
                type="button"
                aria-label="System status"
                aria-expanded={systemPopoverOpen}
                onClick={() => setSystemPopoverOpen((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-[6px] px-2.5 py-1 text-[12px] transition-colors"
                style={{
                  backgroundColor: "var(--bg)",
                  border: "1px solid var(--border)",
                  color: "var(--text-secondary)",
                }}
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{
                    backgroundColor: backendOnline ? "var(--accent-primary)" : "var(--accent-sage)",
                  }}
                />
                <span>
                  {workspaceMode === "live" && backendOnline
                    ? "Live"
                    : workspaceMode === "live"
                    ? "Live (Backend offline)"
                    : "Recorded demo"}
                </span>
              </button>

              {systemPopoverOpen && (
                <div
                  role="dialog"
                  aria-label="System status popover"
                  className="absolute right-0 top-9 z-30 w-64 space-y-2 rounded-[10px] p-3 text-[12px]"
                  style={{
                    backgroundColor: "var(--surface)",
                    border: "1px solid var(--border-strong)",
                    boxShadow: "var(--shadow-float)",
                    color: "var(--text-secondary)",
                  }}
                >
                  <div className="flex items-center justify-between">
                    <span>Execution mode</span>
                    <div className="inline-flex rounded-[6px] border p-0.5" style={{ borderColor: "var(--border)" }}>
                      <button
                        type="button"
                        onClick={() => setWorkspaceMode("live")}
                        className="rounded-[4px] px-2 py-0.5 text-[11px] font-medium"
                        style={{
                          backgroundColor: workspaceMode === "live" ? "var(--accent-soft)" : "transparent",
                          color: workspaceMode === "live" ? "var(--accent)" : "var(--text-muted)",
                        }}
                      >
                        Live
                      </button>
                      <button
                        type="button"
                        onClick={() => setWorkspaceMode("demo")}
                        className="rounded-[4px] px-2 py-0.5 text-[11px] font-medium"
                        style={{
                          backgroundColor: workspaceMode === "demo" ? "var(--accent-soft)" : "transparent",
                          color: workspaceMode === "demo" ? "var(--accent)" : "var(--text-muted)",
                        }}
                      >
                        Demo
                      </button>
                    </div>
                  </div>
                  <div className="flex justify-between">
                    <span>Backend API</span>
                    <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                      {backendOnline ? "127.0.0.1:8000" : "Offline demo"}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Active config</span>
                    <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                      {activeConfigVersion}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>RSI cycles</span>
                    <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                      {rsiCycles}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Admission floor</span>
                    <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                      3 GiB RAM
                    </span>
                  </div>
                  {!backendOnline && (
                    <button
                      type="button"
                      onClick={() => void refreshLiveState()}
                      className="mt-1 flex w-full items-center justify-center gap-1.5 rounded-[6px] px-2.5 py-1.5 text-[12px] font-medium transition-colors"
                      style={{
                        backgroundColor: "var(--surface-secondary)",
                        color: "var(--text-primary)",
                      }}
                    >
                      <RefreshCw className="h-3 w-3" />
                      Retry backend connection
                    </button>
                  )}
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="hidden sm:inline-flex items-center gap-2 rounded-[6px] px-2.5 py-1 text-[12px] transition-colors"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              <Search className="h-3.5 w-3.5" />
              <span>Jump</span>
              <kbd
                className="rounded px-1 py-0.5 font-mono text-[10px]"
                style={{
                  backgroundColor: "var(--surface-secondary)",
                  color: "var(--text-tertiary)",
                }}
              >
                Ctrl+K
              </kbd>
            </button>

            <button
              type="button"
              aria-label={colorTheme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              onClick={() => setColorTheme((m) => (m === "dark" ? "light" : "dark"))}
              className="rounded-[6px] p-1.5 transition-colors"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              {colorTheme === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            </button>

            <button
              type="button"
              aria-label="Open notifications"
              onClick={() =>
                setActiveDrawer((d) => (d === "notifications" ? null : "notifications"))
              }
              className="rounded-[6px] p-1.5 transition-colors"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              <Bell className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              aria-label="Open appearance settings"
              onClick={() => setActiveDrawer((d) => (d === "appearance" ? null : "appearance"))}
              className="rounded-[6px] p-1.5 transition-colors"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              <Sliders className="h-3.5 w-3.5" />
            </button>
          </div>
        </header>

        <main className="min-h-0 min-w-0 flex-1 overflow-hidden">
          <AnimatePresence mode="wait">
            <motion.div
              key={tab}
              initial={{ opacity: 0, y: 15 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.35, ease: "easeOut" }}
              className="h-full w-full min-h-0 min-w-0"
            >
              {tab === "command" && (
            <CommandCenter
              backendOnline={backendOnline}
              workspaceMode={workspaceMode}
              colorTheme={colorTheme}
              ragStatus={ragStatus}
              reflectionStatus={reflectionStatus}
              rsiStatus={rsiStatus}
              readyStatus={readyStatus}
              appearance={appearance}
              lastEvents={lastEvents}
              graph={activeGraph}
              demoRuns={DEMO_DATASET.runs}
              selectedRun={selectedRun}
              threads={threads}
              activeThreadId={activeThreadId}
              queuedDemoRun={queuedDemoRun}
              onClearQueuedRun={() => setQueuedDemoRun(null)}
              onUpdateThreads={setThreads}
              onSelectThread={setActiveThreadId}
              onNewChat={handleCreateNewChat}
              onRetryBackend={() => void refreshLiveState()}
              onSelectRun={setSelectedRunId}
              onOpenExplorer={() => setTab("explorer")}
              onQueryCompleted={handleQueryCompleted}
              onInspect={setInspector}
            />
          )}
          {tab === "explorer" && (
            <KnowledgeExplorer
              graph={activeGraph}
              highlightedChunkIds={highlightedChunks}
              activeQueryLabel={activeQuery}
              focusNodeId={explorerFocusNodeId}
              selectedRun={selectedRun}
              appearance={appearance}
              onToggleLowPerf={() =>
                setAppearance((a) => ({ ...a, lowPerfMode: !a.lowPerfMode }))
              }
              onInspect={setInspector}
            />
          )}
          {tab === "pipeline" && (
            <PipelineExplorer
              lastEvents={lastEvents}
              backendOnline={backendOnline}
              selectedRun={selectedRun}
              onInspect={setInspector}
            />
          )}
          {tab === "rsi" && (
            <RSIEvolutionTree
              versions={versions}
              recommendations={recommendations}
              backendOnline={backendOnline}
              selectedRun={selectedRun}
              demoDataset={DEMO_DATASET}
              onInspect={setInspector}
            />
          )}
          <Suspense
            fallback={
              <div className="p-6 space-y-3">
                <SkeletonBlock className="h-10 w-64" />
                <SkeletonBlock className="h-64 w-full" />
              </div>
            }
          >
            {tab === "playground" && (
              <RAGPlayground
                workspaceMode={backendOnline ? workspaceMode : "demo"}
                backendOnline={backendOnline}
                documents={backendOnline ? documents : DEMO_DOCUMENTS}
                models={models}
                onQueryCompleted={handleQueryCompleted}
                onOpenDocuments={openDocuments}
                onOpenExplorer={openExplorer}
                onOpenPipeline={openPipeline}
                onInspect={setInspector}
              />
            )}
            {tab === "documents" && (
              <DocumentManagement
                workspaceMode={backendOnline ? workspaceMode : "demo"}
                backendOnline={backendOnline}
                documents={documents}
                navigationTarget={docNavTarget}
                onDocumentsChanged={() => void refreshLiveState()}
                onOpenExplorer={openExplorer}
                onInspect={setInspector}
              />
            )}
            {tab === "retrieval" && (
              <RetrievalLab
                workspaceMode={backendOnline ? workspaceMode : "demo"}
                backendOnline={backendOnline}
                onOpenDocuments={openDocuments}
                onOpenExplorer={openExplorer}
                onInspect={setInspector}
              />
            )}
          </Suspense>
          {currentRoute.planned && <PlannedPageView pageId={tab as PlannedTabId} />}
            </motion.div>
          </AnimatePresence>
        </main>
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onNavigate={(nextTab) => setTab(nextTab)}
        onToggleReducedMotion={() =>
          setAppearance((a) => ({ ...a, reducedMotion: !a.reducedMotion }))
        }
        onToggleLowPerf={() =>
          setAppearance((a) => ({ ...a, lowPerfMode: !a.lowPerfMode }))
        }
      />

      <ShellDrawer
        activeDrawer={activeDrawer}
        onClose={() => setActiveDrawer(null)}
        notifications={notifications}
        inspector={inspector}
        appearance={appearance}
        onUpdateAppearance={(patch) => setAppearance((a) => ({ ...a, ...patch }))}
      />
      </div>
    </MotionConfig>
  );
}
