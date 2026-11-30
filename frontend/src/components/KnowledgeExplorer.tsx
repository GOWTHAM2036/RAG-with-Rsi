import { useEffect, useMemo, useRef, useState } from "react";
import {
  Filter,
  Maximize2,
  Minimize2,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  RotateCcw,
  Search,
  Table2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type {
  AppearanceSettings,
  DemoRecordedRun,
  GraphNode,
  InspectorPayload,
  NodeKind,
  ProvenanceGraphResponse,
} from "../types";

interface SimNode extends GraphNode {
  x: number;
  y: number;
  vx: number;
  vy: number;
  radius: number;
}

const NODE_KIND_LABELS: Record<NodeKind, string> = {
  document: "Document",
  revision: "Revision",
  chunk: "Chunk",
  embedding: "Embedding",
  config_version: "Config version",
  query: "Query",
};

const NODE_RADIUS: Record<NodeKind, number> = {
  document: 12,
  revision: 7.5,
  chunk: 5,
  embedding: 3.5,
  config_version: 9.5,
  query: 9,
};

const GRAPH_NODE_COLORS: Record<NodeKind, string> = {
  document: "#FFFFFF",
  revision: "#38BDF8",
  chunk: "#34D399",
  embedding: "#A7F3D0",
  config_version: "#94A3B8",
  query: "#F59E0B",
};

const GRAPH_NODE_RGB: Record<NodeKind, string> = {
  document: "255, 255, 255",
  revision: "56, 189, 248",
  chunk: "52, 211, 153",
  embedding: "167, 243, 208",
  config_version: "148, 163, 184",
  query: "245, 158, 11",
};

function hashUnit(seed: string): number {
  let h = 2166136261;
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 1000) / 1000;
}

export function KnowledgeExplorer({
  graph,
  highlightedChunkIds,
  activeQueryLabel,
  focusNodeId,
  selectedRun,
  appearance,
  onToggleLowPerf,
  onInspect,
}: {
  graph: ProvenanceGraphResponse;
  highlightedChunkIds: string[];
  activeQueryLabel: string | null;
  focusNodeId?: string | null;
  selectedRun?: DemoRecordedRun | null;
  appearance: AppearanceSettings;
  onToggleLowPerf: () => void;
  onInspect: (payload: InspectorPayload) => void;
}) {
  const effectiveHighlightedChunks = useMemo(
    () =>
      highlightedChunkIds.length > 0
        ? highlightedChunkIds
        : selectedRun?.citations.map((c) => c.chunk_id) ?? [],
    [highlightedChunkIds, selectedRun]
  );
  const effectiveQueryLabel = activeQueryLabel ?? selectedRun?.query ?? null;

  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const [filterPanelOpen, setFilterPanelOpen] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [tableView, setTableView] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);

  const [search, setSearch] = useState("");
  const [selectedCluster, setSelectedCluster] = useState("all");
  const [visibleKinds, setVisibleKinds] = useState<Record<NodeKind, boolean>>({
    document: true,
    revision: true,
    chunk: true,
    embedding: true,
    config_version: true,
    query: true,
  });
  const [densityLimit, setDensityLimit] = useState(graph.nodes.length || 80);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(
    focusNodeId ?? graph.nodes[0]?.id ?? null
  );
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);

  const cameraRef = useRef({ panX: 0, panY: 0, zoom: 1 });
  const dragRef = useRef<{
    active: boolean;
    lastX: number;
    lastY: number;
    moved: boolean;
  }>({ active: false, lastX: 0, lastY: 0, moved: false });
  const simNodesRef = useRef<SimNode[]>([]);

  useEffect(() => {
    cameraRef.current.zoom = zoom;
  }, [zoom]);

  useEffect(() => {
    if (focusNodeId) {
      setSelectedNodeId(focusNodeId);
      setInspectorOpen(true);
    }
  }, [focusNodeId]);

  useEffect(() => {
    setDensityLimit((prev) => Math.max(prev, Math.min(200, graph.nodes.length || 80)));
  }, [graph.nodes.length]);

  const clusters = useMemo(() => {
    const set = new Set<string>();
    for (const n of graph.nodes) {
      if (n.cluster) set.add(n.cluster);
    }
    return ["all", ...Array.from(set).sort()];
  }, [graph.nodes]);

  const filteredData = useMemo(() => {
    const q = search.trim().toLowerCase();
    const nodes = graph.nodes
      .filter((n) => visibleKinds[n.kind])
      .filter((n) => selectedCluster === "all" || n.cluster === selectedCluster)
      .filter(
        (n) =>
          !q ||
          n.label.toLowerCase().includes(q) ||
          n.id.toLowerCase().includes(q) ||
          (n.cluster ?? "").toLowerCase().includes(q)
      )
      .slice(0, densityLimit);

    const idSet = new Set(nodes.map((n) => n.id));
    const edges = graph.edges.filter((e) => idSet.has(e.source) && idSet.has(e.target));
    return { nodes, edges };
  }, [graph.nodes, graph.edges, visibleKinds, selectedCluster, search, densityLimit]);

  const degreeMap = useMemo(() => {
    const map = new Map<string, number>();
    for (const e of filteredData.edges) {
      map.set(e.source, (map.get(e.source) ?? 0) + 1);
      map.set(e.target, (map.get(e.target) ?? 0) + 1);
    }
    return map;
  }, [filteredData.edges]);

  const activeFocusId = hoveredNodeId ?? selectedNodeId;
  const neighborIds = useMemo(() => {
    const set = new Set<string>();
    if (!activeFocusId) return set;
    set.add(activeFocusId);
    for (const e of filteredData.edges) {
      if (e.source === activeFocusId) set.add(e.target);
      if (e.target === activeFocusId) set.add(e.source);
    }
    return set;
  }, [activeFocusId, filteredData.edges]);

  const selectedNode = useMemo(
    () =>
      filteredData.nodes.find((n) => n.id === selectedNodeId) ??
      graph.nodes.find((n) => n.id === selectedNodeId) ??
      null,
    [filteredData.nodes, graph.nodes, selectedNodeId]
  );

  const selectedNeighbors = useMemo(() => {
    if (!selectedNode) return [];
    const nodeById = new Map(graph.nodes.map((n) => [n.id, n]));
    const out: { node: GraphNode; relation: string }[] = [];
    for (const e of graph.edges) {
      if (e.source === selectedNode.id && nodeById.has(e.target)) {
        out.push({ node: nodeById.get(e.target)!, relation: e.kind });
      } else if (e.target === selectedNode.id && nodeById.has(e.source)) {
        out.push({ node: nodeById.get(e.source)!, relation: e.kind });
      }
    }
    return out;
  }, [selectedNode, graph.nodes, graph.edges]);

  // Force-directed layout simulation + canvas render loop
  useEffect(() => {
    if (tableView) return;
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    const nodes = filteredData.nodes;
    const edges = filteredData.edges;

    // Seed deterministic initial positions by cluster
    const prevById = new Map(simNodesRef.current.map((n) => [n.id, n]));
    const simNodes: SimNode[] = nodes.map((n, idx) => {
      const existing = prevById.get(n.id);
      if (existing) {
        return { ...n, x: existing.x, y: existing.y, vx: 0, vy: 0, radius: NODE_RADIUS[n.kind] };
      }
      const angle = (idx / Math.max(1, nodes.length)) * Math.PI * 2;
      const dist =
        n.kind === "document" || n.kind === "config_version"
          ? 90 + hashUnit(n.id) * 90
          : 150 + hashUnit(n.id) * 180;
      return {
        ...n,
        x: Math.cos(angle) * dist,
        y: Math.sin(angle) * dist,
        vx: 0,
        vy: 0,
        radius: NODE_RADIUS[n.kind],
      };
    });
    simNodesRef.current = simNodes;

    const simMap = new Map(simNodes.map((n) => [n.id, n]));
    const maxTicks = appearance.lowPerfMode ? 45 : 140;
    let tick = 0;
    let rafId = 0;

    const stepSimulation = () => {
      const nLen = simNodes.length;
      if (nLen === 0) return;

      for (let i = 0; i < nLen; i++) {
        const a = simNodes[i];
        // Gentle centering pull
        a.vx += -a.x * 0.004;
        a.vy += -a.y * 0.004;

        for (let j = i + 1; j < nLen; j++) {
          const b = simNodes[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const d2 = dx * dx + dy * dy + 16;
          if (d2 > 42000) continue;
          const repulse = 480 / d2;
          const fx = dx * repulse;
          const fy = dy * repulse;
          a.vx += fx;
          a.vy += fy;
          b.vx -= fx;
          b.vy -= fy;
        }
      }

      for (const e of edges) {
        const s = simMap.get(e.source);
        const t = simMap.get(e.target);
        if (!s || !t) continue;
        const dx = t.x - s.x;
        const dy = t.y - s.y;
        const dist = Math.hypot(dx, dy) || 1;
        const target = e.kind === "document_contains_chunk" ? 68 : 96;
        const spring = (dist - target) * 0.026;
        const fx = (dx / dist) * spring;
        const fy = (dy / dist) * spring;
        s.vx += fx;
        s.vy += fy;
        t.vx -= fx;
        t.vy -= fy;
      }

      for (const n of simNodes) {
        n.vx *= 0.82;
        n.vy *= 0.82;
        n.x += n.vx;
        n.y += n.vy;
      }
    };

    const draw = () => {
      const rect = container.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(300, Math.floor(rect.width));
      const h = Math.max(240, Math.floor(rect.height));

      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx || typeof ctx.save !== "function") return;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      const cam = cameraRef.current;
      const cx = w / 2 + cam.panX;
      const cy = h / 2 + cam.panY;
      const pulsePhase =
        appearance.reducedMotion || appearance.lowPerfMode
          ? 0.5
          : (Math.sin(performance.now() * 0.0045) + 1) * 0.5;

      const hasFocus = Boolean(activeFocusId);

      // Draw dynamic edges inheriting parent/source node color
      for (const e of edges) {
        const s = simMap.get(e.source);
        const t = simMap.get(e.target);
        if (!s || !t) continue;

        const isHighlightedEdge =
          hasFocus && (e.source === activeFocusId || e.target === activeFocusId);
        const isPrimaryEdge =
          s.kind === "document" || s.kind === "config_version" || s.kind === "query";
        const sx = cx + s.x * cam.zoom;
        const sy = cy + s.y * cam.zoom;
        const tx = cx + t.x * cam.zoom;
        const ty = cy + t.y * cam.zoom;
        const edgeRgb = GRAPH_NODE_RGB[s.kind];

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(tx, ty);
        ctx.strokeStyle = `rgba(${edgeRgb}, ${
          hasFocus ? (isHighlightedEdge ? 0.85 : 0.16) : isPrimaryEdge ? 0.55 : 0.42
        })`;
        ctx.lineWidth = isHighlightedEdge ? 2.2 : isPrimaryEdge ? 1.5 : 1;
        if (isHighlightedEdge && !appearance.lowPerfMode) {
          ctx.shadowColor = GRAPH_NODE_COLORS[s.kind];
          ctx.shadowBlur = 10;
        }
        ctx.stroke();
        ctx.restore();
      }

      // Draw glowing circular nodes
      for (const n of simNodes) {
        const nx = cx + n.x * cam.zoom;
        const ny = cy + n.y * cam.zoom;
        const r = n.radius * Math.max(0.75, Math.min(1.5, cam.zoom));

        const isSelected = n.id === selectedNodeId;
        const isHovered = n.id === hoveredNodeId;
        const isQueryMatch = effectiveHighlightedChunks.includes(n.id);
        const isDimmed = hasFocus && !neighborIds.has(n.id);
        const nodeColor = GRAPH_NODE_COLORS[n.kind];
        const nodeRgb = GRAPH_NODE_RGB[n.kind];

        ctx.globalAlpha = isDimmed ? 0.24 : 1;

        // Outer pulsing aura for selected node
        if (isSelected) {
          const auraRadius = r + 10 + pulsePhase * 7;
          const grad = ctx.createRadialGradient(nx, ny, r * 0.5, nx, ny, auraRadius);
          grad.addColorStop(0, `rgba(${nodeRgb}, 0.42)`);
          grad.addColorStop(1, `rgba(${nodeRgb}, 0)`);
          ctx.beginPath();
          ctx.arc(nx, ny, auraRadius, 0, Math.PI * 2);
          ctx.fillStyle = grad;
          ctx.fill();

          ctx.beginPath();
          ctx.arc(nx, ny, r + 4.5 + pulsePhase * 3, 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(${nodeRgb}, ${0.75 - pulsePhase * 0.35})`;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        } else if (isHovered || isQueryMatch) {
          ctx.beginPath();
          ctx.arc(nx, ny, r + 6, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(${nodeRgb}, 0.25)`;
          ctx.fill();
        }

        // Soft category glow halo + circular node
        ctx.save();
        if (!appearance.lowPerfMode) {
          ctx.shadowColor = nodeColor;
          ctx.shadowBlur = isSelected || isHovered ? 16 : n.kind === "document" ? 12 : 8;
        }
        ctx.beginPath();
        ctx.arc(nx, ny, r, 0, Math.PI * 2);
        ctx.fillStyle = nodeColor;
        ctx.fill();
        ctx.restore();

        if (isSelected || isHovered) {
          ctx.beginPath();
          ctx.arc(nx, ny, r, 0, Math.PI * 2);
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = "#050505";
          ctx.stroke();
        }
      }

      // Draw legible semi-transparent pill badges for labels
      ctx.font = "500 11px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      for (const n of simNodes) {
        const showLabel =
          n.kind === "document" ||
          n.kind === "config_version" ||
          n.kind === "query" ||
          n.id === selectedNodeId ||
          n.id === hoveredNodeId ||
          effectiveHighlightedChunks.includes(n.id) ||
          (cam.zoom >= 1.25 && (!hasFocus || neighborIds.has(n.id)));

        if (!showLabel) continue;
        const isDimmed = hasFocus && !neighborIds.has(n.id);
        ctx.globalAlpha = isDimmed ? 0.22 : 0.98;

        const nx = cx + n.x * cam.zoom;
        const ny = cy + n.y * cam.zoom + n.radius * cam.zoom + 14;
        const label = n.label.length > 26 ? `${n.label.slice(0, 24)}…` : n.label;
        const tw = ctx.measureText(label).width;
        const px = 7;
        const boxW = tw + px * 2;
        const boxH = 20;

        ctx.fillStyle = "rgba(0, 0, 0, 0.75)";
        ctx.strokeStyle = `rgba(${GRAPH_NODE_RGB[n.kind]}, 0.7)`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(nx - boxW / 2, ny - boxH / 2, boxW, boxH, 999);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#F8FAFC";
        ctx.fillText(label, nx, ny + 0.5);
      }

      ctx.restore();
    };

    const renderFrame = () => {
      if (tick < maxTicks && !appearance.reducedMotion) {
        stepSimulation();
        tick++;
      } else if (tick === 0) {
        for (let i = 0; i < 40; i++) stepSimulation();
        tick = maxTicks;
      }
      draw();
      if ((tick < maxTicks || Boolean(selectedNodeId)) && !appearance.reducedMotion && !appearance.lowPerfMode) {
        rafId = requestAnimationFrame(renderFrame);
      }
    };

    renderFrame();

    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => draw()) : null;
    ro?.observe(container);

    return () => {
      cancelAnimationFrame(rafId);
      ro?.disconnect();
    };
  }, [
    filteredData,
    tableView,
    appearance.lowPerfMode,
    appearance.reducedMotion,
    selectedNodeId,
    hoveredNodeId,
    activeFocusId,
    neighborIds,
    effectiveHighlightedChunks,
    zoom,
  ]);

  const hitTestNode = (clientX: number, clientY: number): SimNode | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const cam = cameraRef.current;
    const x = (clientX - rect.left - rect.width / 2 - cam.panX) / cam.zoom;
    const y = (clientY - rect.top - rect.height / 2 - cam.panY) / cam.zoom;

    let closest: SimNode | null = null;
    let bestD = Infinity;
    for (const n of simNodesRef.current) {
      const d = Math.hypot(n.x - x, n.y - y);
      if (d <= n.radius + 8 && d < bestD) {
        bestD = d;
        closest = n;
      }
    }
    return closest;
  };

  const handleResetView = () => {
    cameraRef.current = { panX: 0, panY: 0, zoom: 1 };
    setZoom(1);
  };

  return (
    <div
      className={`flex h-full min-h-0 w-full overflow-hidden ${
        fullscreen ? "fixed inset-0 z-50" : ""
      }`}
      style={{ backgroundColor: "var(--bg)" }}
    >
      {/* Left Collapsible Filter Sidebar */}
      {filterPanelOpen && (
        <aside
          aria-label="Graph filters"
          className="hidden md:flex w-[240px] shrink-0 flex-col min-h-0"
          style={{
            backgroundColor: "var(--surface)",
            borderRight: "1px solid var(--border)",
          }}
        >
          <div
            className="flex h-10 shrink-0 items-center justify-between px-3 text-[12px] font-medium"
            style={{
              borderBottom: "1px solid var(--border)",
              color: "var(--text-primary)",
            }}
          >
            <span className="inline-flex items-center gap-1.5">
              <Filter className="h-3.5 w-3.5" style={{ color: "var(--accent-primary)" }} />
              Filters
            </span>
            <span className="font-mono text-[11px]" style={{ color: "var(--text-tertiary)" }}>
              {filteredData.nodes.length}/{graph.nodes.length}
            </span>
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto p-3 space-y-4 text-[12px]">
            <div>
              <label
                className="mb-1.5 block text-[11px] font-medium uppercase tracking-wider"
                style={{ color: "var(--text-tertiary)" }}
              >
                Search nodes
              </label>
              <div
                className="flex items-center gap-1.5 rounded-[6px] px-2.5 py-1.5"
                style={{
                  backgroundColor: "var(--bg)",
                  border: "1px solid var(--border)",
                }}
              >
                <Search className="h-3.5 w-3.5 shrink-0" style={{ color: "var(--text-tertiary)" }} />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="Filter by label or id..."
                  className="w-full bg-transparent text-[12px] outline-none"
                  style={{ color: "var(--text-primary)" }}
                />
              </div>
            </div>

            <div>
              <label
                className="mb-1.5 block text-[11px] font-medium uppercase tracking-wider"
                style={{ color: "var(--text-tertiary)" }}
              >
                Cluster
              </label>
              <select
                value={selectedCluster}
                onChange={(e) => setSelectedCluster(e.target.value)}
                className="w-full rounded-[6px] px-2.5 py-1.5 text-[12px]"
                style={{
                  backgroundColor: "var(--bg)",
                  border: "1px solid var(--border)",
                  color: "var(--text-primary)",
                }}
              >
                {clusters.map((c) => (
                  <option key={c} value={c}>
                    {c === "all" ? "All clusters" : c}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <div
                className="mb-1.5 text-[11px] font-medium uppercase tracking-wider"
                style={{ color: "var(--text-tertiary)" }}
              >
                Node types
              </div>
              <div className="space-y-1.5">
                {(Object.keys(NODE_KIND_LABELS) as NodeKind[]).map((kind) => (
                  <label
                    key={kind}
                    className="flex items-center justify-between gap-2 cursor-pointer rounded-[6px] px-2 py-1"
                    style={{
                      backgroundColor: visibleKinds[kind] ? "var(--bg)" : "transparent",
                    }}
                  >
                    <span className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={visibleKinds[kind]}
                        style={{ accentColor: "var(--accent-primary)" }}
                        onChange={(e) =>
                          setVisibleKinds((prev) => ({ ...prev, [kind]: e.target.checked }))
                        }
                      />
                      <span style={{ color: "var(--text-primary)" }}>
                        {NODE_KIND_LABELS[kind]}
                      </span>
                    </span>
                    <span
                      className="h-2.5 w-2.5 rounded-full"
                      style={{
                        backgroundColor: GRAPH_NODE_COLORS[kind],
                        boxShadow: `0 0 6px ${GRAPH_NODE_COLORS[kind]}`,
                      }}
                    />
                  </label>
                ))}
              </div>
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span
                  className="font-medium uppercase tracking-wider"
                  style={{ color: "var(--text-tertiary)" }}
                >
                  Density cap
                </span>
                <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                  {densityLimit}
                </span>
              </div>
              <input
                type="range"
                min={10}
                max={Math.max(50, graph.nodes.length)}
                value={densityLimit}
                style={{ accentColor: "var(--accent-primary)" }}
                onChange={(e) => setDensityLimit(Number(e.target.value))}
                className="w-full"
              />
            </div>

            <label className="flex items-center justify-between gap-2 cursor-pointer pt-1">
              <span style={{ color: "var(--text-secondary)" }}>Low-perf mode</span>
              <input
                type="checkbox"
                checked={appearance.lowPerfMode}
                style={{ accentColor: "var(--accent-primary)" }}
                onChange={onToggleLowPerf}
              />
            </label>
          </div>
        </aside>
      )}

      {/* Center Dotted Graph Canvas / Table View */}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        {/* Compact Graph Toolbar */}
        <div
          className="flex h-10 shrink-0 items-center justify-between gap-2 px-3"
          style={{
            backgroundColor: "var(--surface)",
            borderBottom: "1px solid var(--border)",
          }}
        >
          <div className="flex min-w-0 items-center gap-2">
            <button
              type="button"
              onClick={() => setFilterPanelOpen((v) => !v)}
              aria-label={filterPanelOpen ? "Hide filters" : "Show filters"}
              className="hidden md:inline-flex rounded-[6px] p-1"
              style={{
                backgroundColor: "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              {filterPanelOpen ? (
                <PanelLeftClose className="h-3.5 w-3.5" />
              ) : (
                <PanelLeftOpen className="h-3.5 w-3.5" />
              )}
            </button>
            <h1
              className="truncate text-[13px] font-medium"
              style={{ color: "var(--text-primary)" }}
            >
              Provenance explorer
            </h1>
            <span
              className="hidden sm:inline font-mono text-[11px]"
              style={{ color: "var(--text-tertiary)" }}
            >
              {filteredData.nodes.length} nodes · {filteredData.edges.length} edges
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            {!tableView && (
              <>
                <button
                  type="button"
                  aria-label="Zoom out"
                  onClick={() => setZoom((z) => Math.max(0.4, Number((z - 0.15).toFixed(2))))}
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
                  {Math.round(zoom * 100)}%
                </span>
                <button
                  type="button"
                  aria-label="Zoom in"
                  onClick={() => setZoom((z) => Math.min(2.6, Number((z + 0.15).toFixed(2))))}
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
                  aria-label="Reset view"
                  onClick={handleResetView}
                  className="rounded-[6px] p-1"
                  style={{
                    backgroundColor: "var(--bg)",
                    border: "1px solid var(--border)",
                    color: "var(--text-secondary)",
                  }}
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              </>
            )}

            <button
              type="button"
              onClick={() => setTableView((v) => !v)}
              className="inline-flex items-center gap-1 rounded-[6px] px-2 py-1 text-[12px]"
              style={{
                backgroundColor: tableView ? "var(--surface-secondary)" : "var(--bg)",
                border: "1px solid var(--border)",
                color: "var(--text-primary)",
              }}
            >
              <Table2 className="h-3.5 w-3.5" />
              <span>Table View</span>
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
              aria-label={inspectorOpen ? "Hide node inspector" : "Show node inspector"}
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

        {/* Canvas or Accessible Table View */}
        {tableView ? (
          <div className="min-h-0 flex-1 overflow-auto p-4">
            <div
              className="overflow-hidden rounded-[8px]"
              style={{
                backgroundColor: "var(--surface)",
                border: "1px solid var(--border)",
              }}
            >
              <table className="w-full text-left text-[12px]">
                <thead
                  style={{
                    backgroundColor: "var(--surface-secondary)",
                    borderBottom: "1px solid var(--border)",
                    color: "var(--text-secondary)",
                  }}
                >
                  <tr>
                    <th className="px-3 py-2 font-medium">Node</th>
                    <th className="px-3 py-2 font-medium">Type</th>
                    <th className="px-3 py-2 font-medium">Cluster</th>
                    <th className="px-3 py-2 font-medium text-right">Connections</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredData.nodes.map((node) => {
                    const active = node.id === selectedNodeId;
                    return (
                      <tr
                        key={node.id}
                        onClick={() => {
                          setSelectedNodeId(node.id);
                          setInspectorOpen(true);
                          onInspect({
                            kind: "node",
                            title: node.label,
                            provenance: graph.is_demo ? "demo" : "live",
                            summary: `${NODE_KIND_LABELS[node.kind]} · ${node.cluster ?? "root"}`,
                            fields: {
                              id: node.id,
                              kind: node.kind,
                              cluster: node.cluster,
                            },
                          });
                        }}
                        className="cursor-pointer transition-colors"
                        style={{
                          backgroundColor: active ? "var(--surface-secondary)" : "transparent",
                          borderBottom: "1px solid var(--border)",
                        }}
                      >
                        <td className="px-3 py-2 font-medium" style={{ color: "var(--text-primary)" }}>
                          {node.label}
                        </td>
                        <td className="px-3 py-2" style={{ color: "var(--text-secondary)" }}>
                          {NODE_KIND_LABELS[node.kind]}
                        </td>
                        <td
                          className="px-3 py-2 font-mono text-[11px]"
                          style={{ color: "var(--text-tertiary)" }}
                        >
                          {node.cluster ?? "—"}
                        </td>
                        <td
                          className="px-3 py-2 text-right font-mono"
                          style={{ color: "var(--text-primary)" }}
                        >
                          {degreeMap.get(node.id) ?? 0}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <div
            ref={containerRef}
            className="relative min-h-0 flex-1 overflow-hidden select-none"
            style={{
              backgroundColor: "#050505",
              backgroundImage: "radial-gradient(rgba(31, 41, 55, 0.15) 1px, transparent 1px)",
              backgroundSize: "20px 20px",
            }}
            onWheel={(e) => {
              e.preventDefault();
              const delta = e.deltaY < 0 ? 0.1 : -0.1;
              setZoom((z) => Math.max(0.4, Math.min(2.6, Number((z + delta).toFixed(2)))));
            }}
            onMouseDown={(e) => {
              dragRef.current = {
                active: true,
                lastX: e.clientX,
                lastY: e.clientY,
                moved: false,
              };
            }}
            onMouseMove={(e) => {
              if (dragRef.current.active) {
                const dx = e.clientX - dragRef.current.lastX;
                const dy = e.clientY - dragRef.current.lastY;
                if (Math.abs(dx) > 2 || Math.abs(dy) > 2) {
                  dragRef.current.moved = true;
                }
                dragRef.current.lastX = e.clientX;
                dragRef.current.lastY = e.clientY;
                cameraRef.current.panX += dx;
                cameraRef.current.panY += dy;
                // Trigger subtle re-render via hovered state toggle is avoided; draw on RAF/next
                const hit = hitTestNode(e.clientX, e.clientY);
                setHoveredNodeId(hit?.id ?? null);
                return;
              }
              const hit = hitTestNode(e.clientX, e.clientY);
              setHoveredNodeId(hit?.id ?? null);
            }}
            onMouseUp={(e) => {
              const wasMoved = dragRef.current.moved;
              dragRef.current.active = false;
              if (!wasMoved) {
                const hit = hitTestNode(e.clientX, e.clientY);
                if (hit) {
                  setSelectedNodeId(hit.id);
                  setInspectorOpen(true);
                  onInspect({
                    kind: "node",
                    title: hit.label,
                    provenance: graph.is_demo ? "demo" : "live",
                    summary: `${NODE_KIND_LABELS[hit.kind]} · ${hit.cluster ?? "root"}`,
                    fields: {
                      id: hit.id,
                      kind: hit.kind,
                      cluster: hit.cluster,
                    },
                  });
                }
              }
            }}
            onMouseLeave={() => {
              dragRef.current.active = false;
              setHoveredNodeId(null);
            }}
          >
            <canvas ref={canvasRef} className="h-full w-full cursor-grab active:cursor-grabbing" />

            {/* Compact Active Query Badge */}
            {effectiveQueryLabel && (
              <div
                className="pointer-events-none absolute left-3 top-3 max-w-md truncate rounded-full px-3 py-1 text-[11px]"
                style={{
                  backgroundColor: "rgba(0, 0, 0, 0.75)",
                  border: "1px solid rgba(245, 158, 11, 0.45)",
                  color: "#E2E8F0",
                }}
              >
                Query highlight:{" "}
                <span style={{ color: "#FFFFFF" }}>{effectiveQueryLabel}</span>
              </div>
            )}

            {/* Compact Glowing Circular Legend */}
            <div
              className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap items-center gap-3 rounded-full px-3 py-1.5 text-[11px]"
              style={{
                backgroundColor: "rgba(0, 0, 0, 0.75)",
                border: "1px solid rgba(255, 255, 255, 0.14)",
                color: "#CBD5E1",
              }}
            >
              {(
                [
                  ["document", "Doc"],
                  ["revision", "Rev"],
                  ["chunk", "Chunk"],
                  ["embedding", "Embed"],
                  ["config_version", "Config"],
                  ["query", "Query"],
                ] as [NodeKind, string][]
              ).map(([kind, label]) => (
                <span key={kind} className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{
                      backgroundColor: GRAPH_NODE_COLORS[kind],
                      boxShadow: `0 0 6px ${GRAPH_NODE_COLORS[kind]}`,
                    }}
                  />
                  {label}
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Right Collapsible Node Inspector */}
      {inspectorOpen && (
        <aside
          aria-label="Node inspector"
          className="hidden md:flex w-[290px] shrink-0 flex-col min-h-0"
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
            <span>Node inspector</span>
            {selectedNode && (
              <span
                className="rounded-[4px] px-1.5 py-0.5 font-mono text-[10px]"
                style={{
                  backgroundColor: "var(--surface-secondary)",
                  color: "var(--text-secondary)",
                }}
              >
                {NODE_KIND_LABELS[selectedNode.kind]}
              </span>
            )}
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto p-3 space-y-3 text-[12px]">
            {selectedNode ? (
              <>
                <div
                  className="rounded-[8px] p-3 space-y-1.5"
                  style={{
                    backgroundColor: "var(--bg)",
                    border: "1px solid var(--border)",
                  }}
                >
                  <div className="font-medium text-[13px]" style={{ color: "var(--text-primary)" }}>
                    {selectedNode.label}
                  </div>
                  <div className="font-mono text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                    {selectedNode.id}
                  </div>
                  {selectedNode.cluster && (
                    <div className="pt-1 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                      Cluster:{" "}
                      <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                        {selectedNode.cluster}
                      </span>
                    </div>
                  )}
                </div>

                {selectedNode.metadata && Object.keys(selectedNode.metadata).length > 0 && (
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
                      Metadata
                    </div>
                    {Object.entries(selectedNode.metadata).map(([k, v]) => (
                      <div key={k} className="flex justify-between gap-2 text-[11px]">
                        <span style={{ color: "var(--text-secondary)" }}>{k}</span>
                        <span
                          className="truncate font-mono"
                          style={{ color: "var(--text-primary)" }}
                        >
                          {String(v)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}

                <div className="space-y-1.5">
                  <div
                    className="text-[11px] font-medium uppercase tracking-wider"
                    style={{ color: "var(--text-tertiary)" }}
                  >
                    Connected ({selectedNeighbors.length})
                  </div>
                  {selectedNeighbors.length > 0 ? (
                    selectedNeighbors.map(({ node, relation }, idx) => (
                      <button
                        key={`${node.id}-${idx}`}
                        type="button"
                        onClick={() => setSelectedNodeId(node.id)}
                        className="flex w-full items-center justify-between gap-2 rounded-[6px] px-2.5 py-1.5 text-left transition-colors"
                        style={{
                          backgroundColor: "var(--bg)",
                          border: "1px solid var(--border)",
                        }}
                      >
                        <span
                          className="truncate font-medium"
                          style={{ color: "var(--text-primary)" }}
                        >
                          {node.label}
                        </span>
                        <span
                          className="shrink-0 font-mono text-[10px]"
                          style={{ color: "var(--text-tertiary)" }}
                        >
                          {relation}
                        </span>
                      </button>
                    ))
                  ) : (
                    <div className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                      No connected edges in current view.
                    </div>
                  )}
                </div>
              </>
            ) : (
              <div
                className="rounded-[8px] p-4 text-center text-[12px]"
                style={{
                  backgroundColor: "var(--bg)",
                  border: "1px solid var(--border)",
                  color: "var(--text-tertiary)",
                }}
              >
                Click any node on the graph or table to inspect its provenance.
              </div>
            )}
          </div>
        </aside>
      )}
    </div>
  );
}
