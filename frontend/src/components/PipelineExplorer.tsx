import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Crosshair,
  Map as MapIcon,
  Maximize2,
  Minimize2,
  PanelRightClose,
  PanelRightOpen,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type {
  DemoRecordedRun,
  DemoStageKey,
  InspectorPayload,
  PipelineStageNode,
} from "../types";

const NODE_WIDTH = 204;
const NODE_HEIGHT = 112;
const WORLD_WIDTH = 1480;
const WORLD_HEIGHT = 400;
const MIN_ZOOM = 0.3;
const MAX_ZOOM = 3.0;
const ZOOM_STEP = 0.15;
const FIT_PADDING = 40;

interface CameraState {
  x: number;
  y: number;
  zoom: number;
}

const STAGE_KEY_BY_ID: Record<string, DemoStageKey> = {
  query: "Query",
  analysis: "Analysis",
  embedding: "Embedding",
  dense_bm25: "Dense/BM25",
  rrf: "RRF Fusion",
  context: "Context",
  generation: "Generation",
  reflection: "Reflection",
  verification: "Verification",
  answer: "Answer",
};

const BASE_STAGES: PipelineStageNode[] = [
  {
    id: "query",
    label: "Query",
    subtitle: "Input validation & limits",
    status: "completed",
    latencyMs: 1.2,
    provenance: "static",
    x: 20,
    y: 144,
    details: "Validates question length, retrieval mode, and conversation budget.",
    metrics: { endpoint: "/api/v1/rag/query/stream" },
  },
  {
    id: "analysis",
    label: "Analysis",
    subtitle: "CPU query classifier",
    status: "completed",
    latencyMs: 2.4,
    provenance: "static",
    x: 264,
    y: 144,
    details: "Deterministic complexity classification & optional bounded rewrite.",
    metrics: { mode: "deterministic" },
  },
  {
    id: "embedding",
    label: "Embedding",
    subtitle: "SQLite cache & Ollama",
    status: "completed",
    latencyMs: 14.5,
    provenance: "static",
    x: 508,
    y: 144,
    details: "Embeds query vector or falls back to sparse-only when model is absent.",
    metrics: { model: "qwen3-embedding:0.6b" },
  },
  {
    id: "dense_bm25",
    label: "Dense / BM25",
    subtitle: "Cosine + Okapi BM25",
    status: "active",
    latencyMs: 9.8,
    provenance: "static",
    x: 752,
    y: 28,
    details: "Exact float32 cosine similarity paired with custom SQLite inverted BM25.",
    metrics: { vector_dtype: "float32" },
  },
  {
    id: "rrf",
    label: "RRF Fusion",
    subtitle: "Reciprocal Rank Fusion",
    status: "completed",
    latencyMs: 1.6,
    provenance: "static",
    x: 752,
    y: 244,
    details: "Merges dense + sparse rankings using configurable dense/sparse weights and k.",
    metrics: { rrf_k: 60 },
  },
  {
    id: "context",
    label: "Context",
    subtitle: "Token budget pack",
    status: "completed",
    latencyMs: 1.1,
    provenance: "static",
    x: 996,
    y: 144,
    details: "Applies max_context_chars and deduplication across document revisions.",
    metrics: { budget: "bounded" },
  },
  {
    id: "generation",
    label: "Generation",
    subtitle: "Streaming synthesis",
    status: "completed",
    latencyMs: 412,
    provenance: "static",
    x: 1240,
    y: 28,
    details: "Streams grounded answer tokens using active Ollama generator model.",
    metrics: { streaming: "SSE" },
  },
  {
    id: "reflection",
    label: "Reflection",
    subtitle: "Self-critique loop",
    status: "idle",
    latencyMs: 0,
    provenance: "static",
    x: 1240,
    y: 144,
    details: "Bounded critic pass when reflect=true; skips cleanly if single-pass.",
    metrics: { max_iter: 2 },
  },
  {
    id: "verification",
    label: "Verification",
    subtitle: "Citation overlap check",
    status: "completed",
    latencyMs: 3.1,
    provenance: "static",
    x: 1240,
    y: 260,
    details: "Verifies cited chunk IDs and grounding score before final output.",
    metrics: { citations: "enforced" },
  },
  {
    id: "answer",
    label: "Answer",
    subtitle: "SSE final payload",
    status: "completed",
    latencyMs: 0.4,
    provenance: "static",
    x: 1484,
    y: 144,
    details: "Final RAGResponse with provenance citations and stage timings.",
    metrics: { output: "JSON+SSE" },
  },
];

const PIPELINE_EDGES: { from: string; to: string }[] = [
  { from: "query", to: "analysis" },
  { from: "analysis", to: "embedding" },
  { from: "embedding", to: "dense_bm25" },
  { from: "embedding", to: "rrf" },
  { from: "dense_bm25", to: "context" },
  { from: "rrf", to: "context" },
  { from: "context", to: "generation" },
  { from: "generation", to: "reflection" },
  { from: "reflection", to: "verification" },
  { from: "generation", to: "verification" },
  { from: "verification", to: "answer" },
];

function computeBounds(stages: PipelineStageNode[]) {
  if (stages.length === 0) {
    return { minX: 0, minY: 0, maxX: WORLD_WIDTH, maxY: WORLD_HEIGHT, width: WORLD_WIDTH, height: WORLD_HEIGHT };
  }
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const s of stages) {
    minX = Math.min(minX, s.x);
    minY = Math.min(minY, s.y);
    maxX = Math.max(maxX, s.x + NODE_WIDTH);
    maxY = Math.max(maxY, s.y + NODE_HEIGHT);
  }
  return { minX, minY, maxX, maxY, width: maxX - minX, height: maxY - minY };
}

function clampZoom(z: number) {
  return Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Number(z.toFixed(3))));
}

export function PipelineExplorer({
  lastEvents,
  selectedRun,
  backendOnline,
  onInspect,
}: {
  lastEvents: string[];
  selectedRun?: DemoRecordedRun | null;
  backendOnline: boolean;
  onInspect: (payload: InspectorPayload) => void;
}) {
  const [viewMode, setViewMode] = useState<"recorded" | "static">("recorded");
  const [selectedStageId, setSelectedStageId] = useState<string>("dense_bm25");
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [minimapOpen, setMinimapOpen] = useState(true);
  const [fullscreen, setFullscreen] = useState(false);

  const viewportRef = useRef<HTMLDivElement>(null);
  const [viewportSize, setViewportSize] = useState({ width: 900, height: 520 });
  const [camera, setCamera] = useState<CameraState>({ x: 24, y: 48, zoom: 0.65 });
  const hasAutoFitRef = useRef(false);
  const dragRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    camX: number;
    camY: number;
  }>({ active: false, startX: 0, startY: 0, camX: 0, camY: 0 });

  const stages = useMemo<PipelineStageNode[]>(() => {
    const useRecorded = viewMode === "recorded" && (Boolean(selectedRun) || lastEvents.length > 0);
    return BASE_STAGES.map((stage): PipelineStageNode => {
      if (!useRecorded) return stage;
      const stageKey = STAGE_KEY_BY_ID[stage.id];
      const recordedMs = selectedRun?.stage_latencies?.[stageKey];
      const hasLiveEvent = lastEvents.some((ev) => ev.toLowerCase().includes(stage.id));
      const latency = typeof recordedMs === "number" ? recordedMs : stage.latencyMs;
      return {
        ...stage,
        latencyMs: latency,
        provenance: backendOnline && hasLiveEvent ? "recorded" : selectedRun ? "recorded" : "static",
        status:
          stage.id === "reflection" && latency === 0
            ? "skipped"
            : stage.id === "dense_bm25" || stage.id === "generation"
            ? "active"
            : "completed",
      };
    });
  }, [viewMode, selectedRun, lastEvents, backendOnline]);

  const bounds = useMemo(() => computeBounds(stages), [stages]);

  const fitToView = useCallback(
    (w: number, h: number) => {
      if (w <= 0 || h <= 0) return;
      const availW = Math.max(120, w - FIT_PADDING * 2);
      const availH = Math.max(120, h - FIT_PADDING * 2);
      const fitZoom = clampZoom(Math.min(availW / bounds.width, availH / bounds.height, 1.15));
      const x = (w - bounds.width * fitZoom) / 2 - bounds.minX * fitZoom;
      const y = (h - bounds.height * fitZoom) / 2 - bounds.minY * fitZoom;
      setCamera({ x, y, zoom: fitZoom });
    },
    [bounds]
  );

  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    if (typeof ResizeObserver === "undefined") {
      fitToView(900, 520);
      return;
    }
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect) return;
      const w = Math.floor(rect.width);
      const h = Math.floor(rect.height);
      setViewportSize({ width: w, height: h });
      if (!hasAutoFitRef.current && w > 0 && h > 0) {
        hasAutoFitRef.current = true;
        fitToView(w, h);
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [fitToView]);

  const zoomAtPoint = (nextZoomRaw: number, clientX?: number, clientY?: number) => {
    const nextZoom = clampZoom(nextZoomRaw);
    const el = viewportRef.current;
    if (!el) {
      setCamera((c) => ({ ...c, zoom: nextZoom }));
      return;
    }
    const rect = el.getBoundingClientRect();
    const px = clientX !== undefined ? clientX - rect.left : rect.width / 2;
    const py = clientY !== undefined ? clientY - rect.top : rect.height / 2;
    setCamera((c) => {
      const worldX = (px - c.x) / c.zoom;
      const worldY = (py - c.y) / c.zoom;
      return {
        zoom: nextZoom,
        x: px - worldX * nextZoom,
        y: py - worldY * nextZoom,
      };
    });
  };

  const selectedStage = useMemo(
    () => stages.find((s) => s.id === selectedStageId) ?? stages[0],
    [stages, selectedStageId]
  );

  const stageMap = useMemo(() => new Map(stages.map((s) => [s.id, s])), [stages]);

  const totalLatencyMs = useMemo(
    () => stages.reduce((acc, s) => acc + (s.latencyMs ?? 0), 0),
    [stages]
  );

  return (
    <div
      className={`flex h-full min-h-0 w-full overflow-hidden ${
        fullscreen ? "fixed inset-0 z-50" : ""
      }`}
      style={{ backgroundColor: "var(--bg)" }}
    >
      {/* Main Pipeline Canvas Column */}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        {/* Compact Toolbar */}
        <div
          className="flex h-10 shrink-0 items-center justify-between gap-2 px-3"
          style={{
            backgroundColor: "var(--surface)",
            borderBottom: "1px solid var(--border)",
          }}
        >
          <div className="flex min-w-0 items-center gap-2.5">
            <h1
              className="truncate text-[13px] font-medium"
              style={{ color: "var(--text-primary)" }}
            >
              Pipeline Explorer
            </h1>
            <div
              className="inline-flex rounded-[6px] p-0.5 text-[11px]"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
              }}
            >
              <button
                type="button"
                onClick={() => setViewMode("recorded")}
                className="rounded-[4px] px-2 py-0.5 font-medium transition-colors"
                style={{
                  backgroundColor:
                    viewMode === "recorded" ? "var(--surface-secondary)" : "transparent",
                  color:
                    viewMode === "recorded" ? "var(--text-primary)" : "var(--text-secondary)",
                }}
              >
                Recorded execution
              </button>
              <button
                type="button"
                onClick={() => setViewMode("static")}
                className="rounded-[4px] px-2 py-0.5 font-medium transition-colors"
                style={{
                  backgroundColor:
                    viewMode === "static" ? "var(--surface-secondary)" : "transparent",
                  color:
                    viewMode === "static" ? "var(--text-primary)" : "var(--text-secondary)",
                }}
              >
                Static architecture
              </button>
            </div>
            <span
              className="hidden lg:inline font-mono text-[11px]"
              style={{ color: "var(--text-tertiary)" }}
            >
              Total: {totalLatencyMs.toFixed(1)} ms
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              aria-label="Zoom out"
              onClick={() => zoomAtPoint(camera.zoom - ZOOM_STEP)}
              className="rounded-[6px] p-1"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <span
              className="w-10 text-center font-mono text-[11px]"
              style={{ color: "var(--text-secondary)" }}
            >
              {Math.round(camera.zoom * 100)}%
            </span>
            <button
              type="button"
              aria-label="Zoom in"
              onClick={() => zoomAtPoint(camera.zoom + ZOOM_STEP)}
              className="rounded-[6px] p-1"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              aria-label="Fit pipeline to view"
              onClick={() => fitToView(viewportSize.width, viewportSize.height)}
              className="inline-flex items-center gap-1 rounded-[6px] px-2 py-1 text-[11px]"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              <Crosshair className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Fit</span>
            </button>
            <button
              type="button"
              aria-label="Reset camera"
              onClick={() => fitToView(viewportSize.width, viewportSize.height)}
              className="rounded-[6px] p-1"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              aria-label="Toggle minimap"
              onClick={() => setMinimapOpen((v) => !v)}
              className="hidden sm:inline-flex rounded-[6px] p-1"
              style={{
                backgroundColor: minimapOpen ? "var(--surface-secondary)" : "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              <MapIcon className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              aria-label={fullscreen ? "Exit fullscreen" : "Enter fullscreen"}
              onClick={() => setFullscreen((v) => !v)}
              className="rounded-[6px] p-1"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              {fullscreen ? (
                <Minimize2 className="h-3.5 w-3.5" />
              ) : (
                <Maximize2 className="h-3.5 w-3.5" />
              )}
            </button>
            <button
              type="button"
              aria-label={inspectorOpen ? "Hide stage inspector" : "Show stage inspector"}
              onClick={() => setInspectorOpen((v) => !v)}
              className="hidden md:inline-flex rounded-[6px] p-1"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              {inspectorOpen ? (
                <PanelRightClose className="h-3.5 w-3.5" />
              ) : (
                <PanelRightOpen className="h-3.5 w-3.5" />
              )}
            </button>
          </div>
        </div>

        {/* Interactive Dotted Workflow Viewport */}
        <div
          ref={viewportRef}
          className="dotted-canvas relative min-h-0 flex-1 overflow-hidden select-none cursor-grab active:cursor-grabbing"
          onWheel={(e) => {
            e.preventDefault();
            const factor = e.deltaY < 0 ? 1.1 : 0.9;
            zoomAtPoint(camera.zoom * factor, e.clientX, e.clientY);
          }}
          onMouseDown={(e) => {
            if ((e.target as HTMLElement).closest("button[data-stage-node]")) return;
            dragRef.current = {
              active: true,
              startX: e.clientX,
              startY: e.clientY,
              camX: camera.x,
              camY: camera.y,
            };
          }}
          onMouseMove={(e) => {
            if (!dragRef.current.active) return;
            const dx = e.clientX - dragRef.current.startX;
            const dy = e.clientY - dragRef.current.startY;
            setCamera((c) => ({
              ...c,
              x: dragRef.current.camX + dx,
              y: dragRef.current.camY + dy,
            }));
          }}
          onMouseUp={() => {
            dragRef.current.active = false;
          }}
          onMouseLeave={() => {
            dragRef.current.active = false;
          }}
        >
          {/* Single Authoritative Camera Transform Layer */}
          <div
            className="absolute left-0 top-0 origin-top-left"
            style={{
              width: bounds.maxX + 80,
              height: bounds.maxY + 80,
              transform: `translate3d(${camera.x}px, ${camera.y}px, 0) scale(${camera.zoom})`,
            }}
          >
            {/* Orthogonal / Smooth SVG Edges */}
            <svg
              className="pointer-events-none absolute inset-0 overflow-visible"
              width={bounds.maxX + 80}
              height={bounds.maxY + 80}
            >
              {PIPELINE_EDGES.map((edge) => {
                const s = stageMap.get(edge.from);
                const t = stageMap.get(edge.to);
                if (!s || !t) return null;
                const sx = s.x + NODE_WIDTH;
                const sy = s.y + NODE_HEIGHT / 2;
                const tx = t.x;
                const ty = t.y + NODE_HEIGHT / 2;
                const midX = (sx + tx) / 2;
                const isSelectedEdge =
                  selectedStageId === s.id || selectedStageId === t.id;
                const d = `M ${sx} ${sy} C ${midX} ${sy}, ${midX} ${ty}, ${tx} ${ty}`;
                return (
                  <path
                    key={`${edge.from}-${edge.to}`}
                    d={d}
                    fill="none"
                    stroke={isSelectedEdge ? "var(--accent-primary)" : "var(--graph-edge)"}
                    strokeWidth={isSelectedEdge ? 2.2 : 1.5}
                    className={isSelectedEdge ? "animate-flow-dash" : ""}
                    strokeDasharray={isSelectedEdge ? "5 4" : undefined}
                  />
                );
              })}
            </svg>

            {/* Flat n8n-style Stage Nodes */}
            {stages.map((stage) => {
              const selected = stage.id === selectedStageId;
              const statusColor =
                stage.status === "skipped"
                  ? "var(--text-tertiary)"
                  : stage.status === "active"
                  ? "var(--accent-primary)"
                  : "var(--accent-sage)";
              return (
                <button
                  key={stage.id}
                  type="button"
                  data-stage-node={stage.id}
                  onClick={() => {
                    setSelectedStageId(stage.id);
                    setInspectorOpen(true);
                    onInspect({
                      kind: "stage",
                      title: stage.label,
                      provenance: stage.provenance === "recorded" ? "demo" : "static",
                      summary: `${stage.provenance ?? "static"} · ${
                        stage.latencyMs ?? 0
                      } ms`,
                      fields: {
                        id: stage.id,
                        status: stage.status,
                        latency_ms: stage.latencyMs ?? 0,
                      },
                    });
                  }}
                  className="absolute flex flex-col justify-between rounded-[8px] p-3 text-left transition-colors"
                  style={{
                    left: stage.x,
                    top: stage.y,
                    width: NODE_WIDTH,
                    height: NODE_HEIGHT,
                    backgroundColor: "var(--surface)",
                    border: `${selected ? "2px" : "1px"} solid ${
                      selected ? "var(--accent-primary)" : "var(--border-strong)"
                    }`,
                  }}
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-1.5">
                      <span
                        className="h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: statusColor }}
                      />
                      <span
                        className="truncate text-[13px] font-semibold"
                        style={{ color: "var(--text-primary)" }}
                      >
                        {stage.label}
                      </span>
                    </div>
                    <span
                      className="shrink-0 rounded-[4px] px-1.5 py-0.5 font-mono text-[10px]"
                      style={{
                        backgroundColor: "var(--surface-secondary)",
                        color: "var(--text-secondary)",
                      }}
                    >
                      {stage.latencyMs !== undefined ? `${stage.latencyMs}ms` : "—"}
                    </span>
                  </div>

                  <div
                    className="line-clamp-2 text-[11px] leading-snug"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    {stage.subtitle}
                  </div>

                  <div
                    className="flex w-full items-center justify-between pt-1.5 font-mono text-[10px]"
                    style={{
                      borderTop: "1px solid var(--border)",
                      color: "var(--text-tertiary)",
                    }}
                  >
                    <span>{stage.status}</span>
                    <span>{stage.provenance ?? "static"}</span>
                  </div>
                </button>
              );
            })}
          </div>

          {/* Compact Minimap */}
          {minimapOpen && (
            <div
              className="hidden sm:block absolute bottom-3 right-3 rounded-[8px] p-2"
              style={{
                width: 176,
                height: 76,
                backgroundColor: "var(--surface)",
                border: "1px solid var(--border)",
              }}
            >
              <svg
                viewBox={`${bounds.minX - 20} ${bounds.minY - 20} ${bounds.width + 40} ${
                  bounds.height + 40
                }`}
                className="h-full w-full"
              >
                {stages.map((s) => (
                  <rect
                    key={s.id}
                    x={s.x}
                    y={s.y}
                    width={NODE_WIDTH}
                    height={NODE_HEIGHT}
                    rx={14}
                    fill={
                      s.id === selectedStageId
                        ? "var(--accent-primary)"
                        : "var(--surface-secondary)"
                    }
                    stroke="var(--border-strong)"
                    strokeWidth={8}
                  />
                ))}
              </svg>
            </div>
          )}
        </div>
      </div>

      {/* Right Collapsible Stage Inspector */}
      {inspectorOpen && selectedStage && (
        <aside
          aria-label="Stage inspector"
          className="hidden md:flex w-[300px] shrink-0 flex-col min-h-0"
          style={{
            backgroundColor: "var(--surface)",
            borderLeft: "1px solid var(--border)",
          }}
        >
          <div
            className="flex h-10 shrink-0 items-center justify-between px-3 text-[12px] font-medium"
            style={{
              borderBottom: "1px solid var(--border)",
              color: "var(--text-primary)",
            }}
          >
            <span>Stage inspector</span>
            <span
              className="rounded-[4px] px-1.5 py-0.5 font-mono text-[10px]"
              style={{
                backgroundColor: "var(--surface-secondary)",
                color: "var(--text-secondary)",
              }}
            >
              {selectedStage.provenance ?? "static"}
            </span>
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto p-3 space-y-3 text-[12px]">
            <div
              className="rounded-[8px] p-3 space-y-1.5"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
              }}
            >
              <div className="text-[14px] font-semibold" style={{ color: "var(--text-primary)" }}>
                {selectedStage.label}
              </div>
              <div style={{ color: "var(--text-secondary)" }}>{selectedStage.subtitle}</div>
              <p className="pt-1 leading-relaxed" style={{ color: "var(--text-primary)" }}>
                {selectedStage.details}
              </p>
            </div>

            <div
              className="rounded-[8px] p-3 space-y-1.5"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
              }}
            >
              <div
                className="text-[11px] font-medium uppercase tracking-wider"
                style={{ color: "var(--text-tertiary)" }}
              >
                Execution Metrics
              </div>
              <div className="flex justify-between">
                <span style={{ color: "var(--text-secondary)" }}>Status</span>
                <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                  {selectedStage.status}
                </span>
              </div>
              <div className="flex justify-between">
                <span style={{ color: "var(--text-secondary)" }}>Latency</span>
                <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                  {selectedStage.latencyMs ?? 0} ms
                </span>
              </div>
              {selectedStage.metrics &&
                Object.entries(selectedStage.metrics).map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-2">
                    <span style={{ color: "var(--text-secondary)" }}>{k}</span>
                    <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                      {String(v)}
                    </span>
                  </div>
                ))}
            </div>

            {selectedRun && (
              <div
                className="rounded-[8px] p-3 space-y-1 text-[11px]"
                style={{
                  backgroundColor: "var(--bg)",
                  border: "1px solid var(--border)",
                  color: "var(--text-secondary)",
                }}
              >
                <div
                  className="text-[11px] font-medium uppercase tracking-wider"
                  style={{ color: "var(--text-tertiary)" }}
                >
                  Active Recorded Run
                </div>
                <div className="font-medium line-clamp-2" style={{ color: "var(--text-primary)" }}>
                  {selectedRun.query}
                </div>
                <div className="font-mono">
                  {selectedRun.config_version} · {selectedRun.total_latency_ms} ms total
                </div>
              </div>
            )}
          </div>
        </aside>
      )}
    </div>
  );
}
