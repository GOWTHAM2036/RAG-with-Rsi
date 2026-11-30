import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, animate, motion, useMotionValue } from "framer-motion";
import { ShieldCheck, Terminal } from "lucide-react";
import { DEMO_DATASET } from "../api";
import { DEMO_RSI_CANDIDATES } from "../data/demoCorpus";
import type {
  ConfigurationVersion,
  DemoDataset,
  DemoRecordedRun,
  InspectorPayload,
  PromotionRecommendation,
  RSICandidateRecord,
} from "../types";
import { ProvenanceBadge } from "./ui/Primitives";

type RSITab = "cycles" | "lineage" | "promotion";

function splitSentences(text: string): string[] {
  return text
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function AnimatedMetricValue({
  target,
  decimals = 0,
  suffix = "",
}: {
  target: number;
  decimals?: number;
  suffix?: string;
}) {
  const mv = useMotionValue(0);
  const [display, setDisplay] = useState(() =>
    decimals > 0 ? (0).toFixed(decimals) : "0"
  );

  useEffect(() => {
    const controls = animate(mv, target, {
      duration: 0.85,
      ease: "easeOut",
      onUpdate: (latest) => {
        setDisplay(decimals > 0 ? latest.toFixed(decimals) : String(Math.round(latest)));
      },
    });
    return () => controls.stop();
  }, [mv, target, decimals]);

  return (
    <>
      {display}
      {suffix}
    </>
  );
}

const containerVariants = {
  hidden: { opacity: 0 },
  visible: {
    opacity: 1,
    transition: {
      staggerChildren: 0.08,
    },
  },
};

const kpiItemVariants = {
  hidden: { opacity: 0, y: 12 },
  visible: {
    opacity: 1,
    y: 0,
    transition: { duration: 0.35, ease: "easeOut" as const },
  },
};

export function RSIEvolutionTree({
  versions,
  recommendations,
  demoDataset = DEMO_DATASET,
  onInspect,
}: {
  versions: ConfigurationVersion[];
  recommendations: PromotionRecommendation[];
  backendOnline: boolean;
  selectedRun?: DemoRecordedRun | null;
  demoDataset?: DemoDataset;
  onInspect: (payload: InspectorPayload) => void;
}) {
  const isDemo = versions.length === 0;
  const [activeTab, setActiveTab] = useState<RSITab>("cycles");
  const [selectedCycle, setSelectedCycle] = useState<number>(
    demoDataset.rsi_cycle_history[demoDataset.rsi_cycle_history.length - 1]?.cycle ?? 5
  );
  const [hoveredCycle, setHoveredCycle] = useState<number | null>(null);

  const comparison = demoDataset.baseline_vs_evolved;
  const cycleHistory = demoDataset.rsi_cycle_history;

  const baselineSentences = useMemo(
    () => new Set(splitSentences(comparison.baseline.answer)),
    [comparison.baseline.answer]
  );
  const evolvedSentences = useMemo(
    () => splitSentences(comparison.evolved.answer),
    [comparison.evolved.answer]
  );

  const records = useMemo<RSICandidateRecord[]>(() => {
    if (!isDemo) {
      return versions.map((v) => ({
        versionId: v.version_id,
        parentVersionId: v.parent_version_id,
        fingerprint: v.fingerprint,
        outcome: v.active ? "baseline" : "inconclusive",
        approved: v.approved,
        active: v.active,
        isDemo: false,
        changedParameters: {},
        qualityDelta: "see eval store",
        ci95: "via experiment report",
        latencyDeltaMs: "—",
        ramDeltaMiB: "—",
        notes: `Live SQLite configuration (${v.created_at}).`,
      }));
    }
    return DEMO_RSI_CANDIDATES;
  }, [isDemo, versions]);

  const [selectedId, setSelectedId] = useState<string>(
    records[1]?.versionId ?? records[0]?.versionId ?? "v0_baseline"
  );
  const candidate = records.find((r) => r.versionId === selectedId) ?? records[0];
  const activeCyclePoint =
    cycleHistory.find((pt) => pt.cycle === selectedCycle) ??
    cycleHistory[cycleHistory.length - 1];

  const latencyReductionPct =
    comparison.baseline.metrics.latency_ms > 0
      ? Math.round(
          ((comparison.baseline.metrics.latency_ms - comparison.evolved.metrics.latency_ms) /
            comparison.baseline.metrics.latency_ms) *
            100
        )
      : 0;

  const coverageGainPts = Math.round(
    (comparison.evolved.metrics.citation_coverage -
      comparison.baseline.metrics.citation_coverage) *
      100
  );

  const groundednessDelta = (
    comparison.evolved.metrics.groundedness - comparison.baseline.metrics.groundedness
  ).toFixed(2);

  const chartW = 540;
  const chartH = 190;
  const padL = 36;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const minScore = 0.65;
  const maxScore = 1.0;

  const chartPoints = useMemo(() => {
    const usableW = chartW - padL - padR;
    const usableH = chartH - padT - padB;
    return cycleHistory.map((pt, i) => {
      const x =
        padL + (cycleHistory.length > 1 ? (i / (cycleHistory.length - 1)) * usableW : usableW / 2);
      const norm = Math.max(0, Math.min(1, (pt.score - minScore) / (maxScore - minScore)));
      const y = padT + (1 - norm) * usableH;
      return { ...pt, x, y };
    });
  }, [cycleHistory]);

  const linePathD = useMemo(() => {
    if (chartPoints.length === 0) return "";
    return chartPoints
      .map((p, idx) => `${idx === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
      .join(" ");
  }, [chartPoints]);

  const hoveredPoint =
    hoveredCycle !== null ? chartPoints.find((p) => p.cycle === hoveredCycle) ?? null : null;

  return (
    <div
      className="flex h-full min-h-0 w-full flex-col overflow-hidden"
      style={{ backgroundColor: "var(--bg)" }}
    >
      {/* Top Experiment Header & Sliding Glass Sub-Navigation Tabs */}
      <div
        className="flex h-12 shrink-0 items-center justify-between gap-3 px-4 backdrop-blur-md"
        style={{
          backgroundColor: "var(--surface)",
          borderBottom: "1px solid var(--border)",
        }}
      >
        <div className="flex items-center gap-2.5">
          <h1
            className="text-[14px] font-semibold"
            style={{ color: "var(--text-primary)" }}
          >
            RSI Evolution
          </h1>
          <ProvenanceBadge kind={isDemo ? "DEMO" : "LIVE"} />
        </div>

        <div className="flex items-center gap-1">
          {(
            [
              ["cycles", "Experiments & Cycles"],
              ["lineage", "Config Lineage"],
              ["promotion", "Promotion & Governance"],
            ] as [RSITab, string][]
          ).map(([id, label]) => {
            const active = activeTab === id;
            return (
              <motion.button
                key={id}
                type="button"
                whileTap={{ scale: 0.97 }}
                onClick={() => setActiveTab(id)}
                className="relative rounded-[8px] px-3 py-1.5 text-[12px] font-medium transition-colors"
                style={{
                  color: active ? "var(--text-primary)" : "var(--text-secondary)",
                }}
              >
                {active && (
                  <motion.span
                    layoutId="rsiTabIndicator"
                    transition={{ type: "spring", stiffness: 400, damping: 30 }}
                    className="absolute inset-0 rounded-[8px] backdrop-blur-md border border-white/20"
                    style={{
                      backgroundColor: "var(--surface-secondary)",
                      borderColor: "var(--border-strong)",
                    }}
                  />
                )}
                <span className="relative z-10">{label}</span>
              </motion.button>
            );
          })}
        </div>
      </div>

      {/* Scrollable Main Content with Staggered Reveal */}
      <div className="min-h-0 flex-1 overflow-y-auto p-4 lg:p-6">
        <motion.div
          variants={containerVariants}
          initial="hidden"
          animate="visible"
          className="mx-auto max-w-6xl space-y-5"
        >
          {/* Top KPI Cards with Rolling Counter Animations */}
          <motion.div variants={containerVariants} className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <motion.div
              variants={kpiItemVariants}
              whileHover={{ y: -2 }}
              className="rounded-[10px] p-3.5 backdrop-blur-md"
              style={{
                backgroundColor: "var(--surface)",
                border: "1px solid var(--border)",
              }}
            >
              <div className="text-[11px] font-medium" style={{ color: "var(--text-tertiary)" }}>
                Answer Quality (v0 → v3)
              </div>
              <div className="mt-1 flex items-baseline gap-2">
                <span
                  className="font-mono text-[20px] font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  <AnimatedMetricValue
                    target={comparison.evolved.metrics.answer_quality}
                    decimals={2}
                  />
                </span>
                <span
                  className="font-mono text-[11px]"
                  style={{ color: "var(--accent-primary)" }}
                >
                  from {comparison.baseline.metrics.answer_quality.toFixed(2)}
                </span>
              </div>
            </motion.div>

            <motion.div
              variants={kpiItemVariants}
              whileHover={{ y: -2 }}
              className="rounded-[10px] p-3.5 backdrop-blur-md"
              style={{
                backgroundColor: "var(--surface)",
                border: "1px solid var(--border)",
              }}
            >
              <div className="text-[11px] font-medium" style={{ color: "var(--text-tertiary)" }}>
                Citation Coverage
              </div>
              <div className="mt-1 flex items-baseline gap-2">
                <span
                  className="font-mono text-[20px] font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  <AnimatedMetricValue
                    target={Math.round(comparison.evolved.metrics.citation_coverage * 100)}
                    suffix="%"
                  />
                </span>
                <span
                  className="font-mono text-[11px]"
                  style={{ color: "var(--accent-primary)" }}
                >
                  +{coverageGainPts} pts
                </span>
              </div>
            </motion.div>

            <motion.div
              variants={kpiItemVariants}
              whileHover={{ y: -2 }}
              className="rounded-[10px] p-3.5 backdrop-blur-md"
              style={{
                backgroundColor: "var(--surface)",
                border: "1px solid var(--border)",
              }}
            >
              <div className="text-[11px] font-medium" style={{ color: "var(--text-tertiary)" }}>
                Groundedness
              </div>
              <div className="mt-1 flex items-baseline gap-2">
                <span
                  className="font-mono text-[20px] font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  <AnimatedMetricValue
                    target={comparison.evolved.metrics.groundedness}
                    decimals={2}
                  />
                </span>
                <span
                  className="font-mono text-[11px]"
                  style={{ color: "var(--accent-primary)" }}
                >
                  +{groundednessDelta}
                </span>
              </div>
            </motion.div>

            <motion.div
              variants={kpiItemVariants}
              whileHover={{ y: -2 }}
              className="rounded-[10px] p-3.5 backdrop-blur-md"
              style={{
                backgroundColor: "var(--surface)",
                border: "1px solid var(--border)",
              }}
            >
              <div className="text-[11px] font-medium" style={{ color: "var(--text-tertiary)" }}>
                End-to-End Latency
              </div>
              <div className="mt-1 flex items-baseline gap-2">
                <span
                  className="font-mono text-[20px] font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  <AnimatedMetricValue
                    target={comparison.evolved.metrics.latency_ms}
                    suffix=" ms"
                  />
                </span>
                <span
                  className="font-mono text-[11px]"
                  style={{ color: "var(--accent-primary)" }}
                >
                  -{latencyReductionPct}% vs v0
                </span>
              </div>
            </motion.div>
          </motion.div>

          <AnimatePresence mode="wait">
            {activeTab === "cycles" && (
              <motion.div
                key="tab-cycles"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.25, ease: "easeOut" }}
                className="space-y-5"
              >
                {/* Cycle History Line Chart + Selected Cycle Detail */}
                <div className="grid gap-4 lg:grid-cols-12">
                  <div
                    className="relative lg:col-span-8 rounded-[10px] p-4"
                    style={{
                      backgroundColor: "var(--surface)",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <div className="mb-3 flex items-center justify-between">
                      <div>
                        <h2
                          className="text-[13px] font-semibold"
                          style={{ color: "var(--text-primary)" }}
                        >
                          RSI Cycle History (0–5)
                        </h2>
                        <p className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                          Click or hover any cycle node to inspect candidate promotion decision
                        </p>
                      </div>
                      <span
                        className="font-mono text-[11px]"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        {isDemo ? "Recorded dataset" : "Live store"}
                      </span>
                    </div>

                    <div className="relative">
                      <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full h-auto overflow-visible">
                        {[0.7, 0.8, 0.9, 1.0].map((tick) => {
                          const norm = (tick - minScore) / (maxScore - minScore);
                          const y = padT + (1 - norm) * (chartH - padT - padB);
                          return (
                            <g key={tick}>
                              <line
                                x1={padL}
                                y1={y}
                                x2={chartW - padR}
                                y2={y}
                                stroke="var(--border)"
                                strokeDasharray="3 3"
                              />
                              <text
                                x={padL - 6}
                                y={y + 3}
                                textAnchor="end"
                                fill="var(--text-tertiary)"
                                fontSize="10"
                                fontFamily="JetBrains Mono, monospace"
                              >
                                {tick.toFixed(2)}
                              </text>
                            </g>
                          );
                        })}

                        <motion.path
                          d={linePathD}
                          fill="none"
                          stroke="var(--accent-primary)"
                          strokeWidth="2.2"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          initial={{ pathLength: 0 }}
                          animate={{ pathLength: 1 }}
                          transition={{ duration: 0.8, ease: "easeInOut" }}
                        />

                        {chartPoints.map((pt, idx) => {
                          const active = pt.cycle === selectedCycle;
                          const hovered = pt.cycle === hoveredCycle;
                          const promoted =
                            pt.status === "promoted" ||
                            pt.status === "baseline" ||
                            pt.status === "incumbent";
                          const dotColor = promoted ? "var(--accent-primary)" : "var(--error)";
                          return (
                            <g
                              key={pt.cycle}
                              tabIndex={0}
                              role="button"
                              aria-label={`Inspect cycle C${pt.cycle}`}
                              className="cursor-pointer outline-none"
                              onClick={() => setSelectedCycle(pt.cycle)}
                              onMouseEnter={() => setHoveredCycle(pt.cycle)}
                              onMouseLeave={() => setHoveredCycle(null)}
                              onFocus={() => setHoveredCycle(pt.cycle)}
                              onBlur={() => setHoveredCycle(null)}
                            >
                              {(active || hovered) && (
                                <motion.circle
                                  cx={pt.x}
                                  cy={pt.y}
                                  initial={{ r: 7, opacity: 0.5 }}
                                  animate={{ r: [8, 13, 8], opacity: [0.45, 0.15, 0.45] }}
                                  transition={{ duration: 1.6, repeat: Infinity, ease: "easeInOut" }}
                                  fill={dotColor}
                                />
                              )}
                              <motion.circle
                                cx={pt.x}
                                cy={pt.y}
                                r={active || hovered ? 6 : 4.5}
                                fill={promoted ? "var(--accent-primary)" : "var(--surface)"}
                                stroke={dotColor}
                                strokeWidth="2"
                                initial={{ scale: 0 }}
                                animate={{ scale: [0, 1.25, 1] }}
                                transition={{
                                  duration: 0.4,
                                  delay: 0.25 + idx * 0.07,
                                  ease: "easeOut",
                                }}
                                style={{ transformOrigin: `${pt.x}px ${pt.y}px` }}
                              />
                              <text
                                x={pt.x}
                                y={chartH - 8}
                                textAnchor="middle"
                                fill={active ? "var(--text-primary)" : "var(--text-tertiary)"}
                                fontSize="10"
                                fontFamily="JetBrains Mono, monospace"
                                fontWeight={active ? "600" : "400"}
                              >
                                C{pt.cycle}
                              </text>
                            </g>
                          );
                        })}
                      </svg>

                      {/* Floating Frosted-Glass Tooltip */}
                      <AnimatePresence>
                        {hoveredPoint && (
                          <motion.div
                            key={hoveredPoint.cycle}
                            initial={{ opacity: 0, y: 6, scale: 0.95 }}
                            animate={{ opacity: 1, y: 0, scale: 1 }}
                            exit={{ opacity: 0, y: 4, scale: 0.95 }}
                            transition={{ type: "spring", stiffness: 360, damping: 24 }}
                            className="pointer-events-none absolute top-2 right-2 rounded-[10px] px-3 py-2 text-[11px] backdrop-blur-md border border-white/20"
                            style={{
                              backgroundColor: "var(--surface)",
                              borderColor: "var(--border-strong)",
                              boxShadow: "var(--shadow-float)",
                            }}
                          >
                            <div className="font-mono font-semibold" style={{ color: "var(--text-primary)" }}>
                              C{hoveredPoint.cycle} · {hoveredPoint.version_id}
                            </div>
                            <div className="mt-0.5 flex items-center gap-2" style={{ color: "var(--text-secondary)" }}>
                              <span className="font-mono">Score {hoveredPoint.score.toFixed(2)}</span>
                              <span>·</span>
                              <span className="capitalize">{hoveredPoint.status}</span>
                            </div>
                          </motion.div>
                        )}
                      </AnimatePresence>
                    </div>
                  </div>

                  {/* Right Cycle Details Card with Crossfade */}
                  <div
                    className="lg:col-span-4 rounded-[10px] p-4 flex flex-col justify-between space-y-3"
                    style={{
                      backgroundColor: "var(--surface)",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <AnimatePresence mode="wait">
                      {activeCyclePoint && (
                        <motion.div
                          key={activeCyclePoint.cycle}
                          initial={{ opacity: 0, x: 6 }}
                          animate={{ opacity: 1, x: 0 }}
                          exit={{ opacity: 0, x: -6 }}
                          transition={{ duration: 0.2, ease: "easeOut" }}
                          className="space-y-3 text-[12px]"
                        >
                          <div className="flex items-center justify-between">
                            <span
                              className="font-mono text-[12px] font-semibold"
                              style={{ color: "var(--text-primary)" }}
                            >
                              Cycle {activeCyclePoint.cycle} · {activeCyclePoint.version_id}
                            </span>
                            <span
                              className="rounded-[4px] px-1.5 py-0.5 font-mono text-[10px] font-medium"
                              style={{
                                backgroundColor: "var(--surface-secondary)",
                                color:
                                  activeCyclePoint.status === "rejected"
                                    ? "var(--error)"
                                    : "var(--accent-primary)",
                              }}
                            >
                              {activeCyclePoint.status}
                            </span>
                          </div>

                          <div className="space-y-1.5">
                            <div className="flex justify-between">
                              <span style={{ color: "var(--text-secondary)" }}>Quality score</span>
                              <span
                                className="font-mono font-medium"
                                style={{ color: "var(--text-primary)" }}
                              >
                                {activeCyclePoint.score.toFixed(2)}
                              </span>
                            </div>
                            <div className="flex justify-between">
                              <span style={{ color: "var(--text-secondary)" }}>Decision</span>
                              <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                                {activeCyclePoint.status === "rejected" ? "Reverted" : "Kept"}
                              </span>
                            </div>
                          </div>

                          <p
                            className="rounded-[6px] p-2.5 leading-relaxed"
                            style={{
                              backgroundColor: "var(--bg)",
                              border: "1px solid var(--border)",
                              color: "var(--text-secondary)",
                            }}
                          >
                            {activeCyclePoint.label}
                          </p>
                        </motion.div>
                      )}
                    </AnimatePresence>

                    <div className="space-y-1.5">
                      <div
                        className="text-[11px] font-medium uppercase tracking-wider"
                        style={{ color: "var(--text-tertiary)" }}
                      >
                        All Cycles
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {cycleHistory.map((pt) => {
                          const isSelected = pt.cycle === selectedCycle;
                          return (
                            <motion.button
                              key={pt.cycle}
                              type="button"
                              whileTap={{ scale: 0.96 }}
                              onClick={() => setSelectedCycle(pt.cycle)}
                              className="relative rounded-[6px] px-2 py-1 font-mono text-[11px]"
                              style={{
                                backgroundColor: "var(--bg)",
                                border: "1px solid var(--border)",
                                color: "var(--text-primary)",
                              }}
                            >
                              {isSelected && (
                                <motion.span
                                  layoutId="activeCyclePill"
                                  transition={{ type: "spring", stiffness: 420, damping: 32 }}
                                  className="absolute inset-0 rounded-[6px]"
                                  style={{
                                    backgroundColor: "var(--surface-secondary)",
                                    border: "1px solid var(--accent-primary)",
                                  }}
                                />
                              )}
                              <span className="relative z-10">
                                C{pt.cycle}: {pt.score.toFixed(2)}
                              </span>
                            </motion.button>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                </div>

                {/* Side-by-side Baseline v0 vs Evolved v3 Comparison */}
                <div
                  className="rounded-[10px] p-4 space-y-3"
                  style={{
                    backgroundColor: "var(--surface)",
                    border: "1px solid var(--border)",
                  }}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2
                        className="text-[13px] font-semibold"
                        style={{ color: "var(--text-primary)" }}
                      >
                        Side-by-Side Output Diff: Baseline v0 vs Evolved v3
                      </h2>
                      <p className="text-[12px]" style={{ color: "var(--text-secondary)" }}>
                        Query: {comparison.question}
                      </p>
                    </div>
                  </div>

                  <div className="grid gap-3 md:grid-cols-2">
                    <div
                      className="rounded-[8px] p-3.5 space-y-2"
                      style={{
                        backgroundColor: "var(--bg)",
                        border: "1px solid var(--border)",
                      }}
                    >
                      <div className="flex items-center justify-between text-[11px]">
                        <span
                          className="font-mono font-semibold"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          {comparison.baseline.version} ({comparison.baseline.label})
                        </span>
                        <span className="font-mono" style={{ color: "var(--text-tertiary)" }}>
                          {comparison.baseline.metrics.latency_ms} ms ·{" "}
                          {Math.round(comparison.baseline.metrics.citation_coverage * 100)}%
                          coverage
                        </span>
                      </div>
                      <p
                        className="text-[13px] leading-relaxed"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        {comparison.baseline.answer}
                      </p>
                    </div>

                    <motion.div
                      whileHover={{
                        y: -2,
                        boxShadow: "0 10px 30px -10px rgba(16, 185, 129, 0.22)",
                      }}
                      transition={{ duration: 0.2 }}
                      className="rounded-[8px] p-3.5 space-y-2"
                      style={{
                        backgroundColor: "var(--bg)",
                        border: "1px solid var(--accent-primary)",
                      }}
                    >
                      <div className="flex items-center justify-between text-[11px]">
                        <span
                          className="font-mono font-semibold"
                          style={{ color: "var(--accent-primary)" }}
                        >
                          {comparison.evolved.version} ({comparison.evolved.label})
                        </span>
                        <span className="font-mono" style={{ color: "var(--text-secondary)" }}>
                          {comparison.evolved.metrics.latency_ms} ms ·{" "}
                          {Math.round(comparison.evolved.metrics.citation_coverage * 100)}% coverage
                        </span>
                      </div>
                      <p
                        className="text-[13px] leading-relaxed space-y-1"
                        style={{ color: "var(--text-primary)" }}
                      >
                        {evolvedSentences.map((sentence, idx) => {
                          const isNew = !baselineSentences.has(sentence);
                          return (
                            <motion.span
                              key={idx}
                              initial={isNew ? { opacity: 0 } : false}
                              animate={{ opacity: 1 }}
                              transition={{
                                duration: 0.4,
                                delay: isNew ? 0.15 + idx * 0.1 : 0,
                              }}
                              className={isNew ? "rounded px-1" : ""}
                              style={
                                isNew
                                  ? { backgroundColor: "var(--surface-secondary)" }
                                  : undefined
                              }
                            >
                              {sentence}{" "}
                            </motion.span>
                          );
                        })}
                      </p>
                    </motion.div>
                  </div>
                </div>
              </motion.div>
            )}

            {activeTab === "lineage" && (
              <motion.div
                key="tab-lineage"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.25, ease: "easeOut" }}
                className="grid gap-4 lg:grid-cols-12"
              >
                <div
                  className="lg:col-span-7 overflow-hidden rounded-[8px]"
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
                        <th className="px-3 py-2 font-medium">Version</th>
                        <th className="px-3 py-2 font-medium">Outcome</th>
                        <th className="px-3 py-2 font-medium">Quality Δ</th>
                        <th className="px-3 py-2 font-medium">Latency Δ</th>
                      </tr>
                    </thead>
                    <tbody>
                      {records.map((rec) => {
                        const active = rec.versionId === candidate?.versionId;
                        return (
                          <tr
                            key={rec.versionId}
                            onClick={() => {
                              setSelectedId(rec.versionId);
                              onInspect({
                                kind: "version",
                                title: rec.versionId,
                                provenance: rec.isDemo ? "demo" : "live",
                                summary: `${rec.outcome} · ${rec.qualityDelta}`,
                                fields: {
                                  version_id: rec.versionId,
                                  outcome: rec.outcome,
                                  quality_delta: rec.qualityDelta,
                                  latency_delta: rec.latencyDeltaMs,
                                },
                              });
                            }}
                            className="cursor-pointer transition-colors"
                            style={{
                              backgroundColor: active ? "var(--surface-secondary)" : "transparent",
                              borderBottom: "1px solid var(--border)",
                            }}
                          >
                            <td
                              className="px-3 py-2 font-mono font-medium"
                              style={{ color: "var(--text-primary)" }}
                            >
                              {rec.versionId}
                            </td>
                            <td
                              className="px-3 py-2 font-mono text-[11px]"
                              style={{
                                color:
                                  rec.outcome === "rejected"
                                    ? "var(--error)"
                                    : "var(--accent-primary)",
                              }}
                            >
                              {rec.outcome}
                            </td>
                            <td
                              className="px-3 py-2 font-mono"
                              style={{ color: "var(--text-primary)" }}
                            >
                              {rec.qualityDelta}
                            </td>
                            <td
                              className="px-3 py-2 font-mono"
                              style={{ color: "var(--text-secondary)" }}
                            >
                              {rec.latencyDeltaMs}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {candidate && (
                  <div
                    className="lg:col-span-5 rounded-[8px] p-4 space-y-3 text-[12px]"
                    style={{
                      backgroundColor: "var(--surface)",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <div className="flex items-center justify-between">
                      <span
                        className="font-mono text-[13px] font-semibold"
                        style={{ color: "var(--text-primary)" }}
                      >
                        {candidate.versionId}
                      </span>
                      <span
                        className="font-mono text-[11px]"
                        style={{ color: "var(--text-tertiary)" }}
                      >
                        parent: {candidate.parentVersionId ?? "root"}
                      </span>
                    </div>
                    <p className="leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                      {candidate.notes}
                    </p>
                    <div
                      className="rounded-[6px] p-2.5 space-y-1 font-mono text-[11px]"
                      style={{
                        backgroundColor: "var(--bg)",
                        border: "1px solid var(--border)",
                      }}
                    >
                      <div className="flex justify-between">
                        <span style={{ color: "var(--text-tertiary)" }}>95% CI</span>
                        <span style={{ color: "var(--text-primary)" }}>{candidate.ci95}</span>
                      </div>
                      <div className="flex justify-between">
                        <span style={{ color: "var(--text-tertiary)" }}>RAM delta</span>
                        <span style={{ color: "var(--text-primary)" }}>
                          {candidate.ramDeltaMiB}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span style={{ color: "var(--text-tertiary)" }}>Fingerprint</span>
                        <span style={{ color: "var(--text-primary)" }}>
                          {candidate.fingerprint.slice(0, 12)}
                        </span>
                      </div>
                    </div>
                  </div>
                )}
              </motion.div>
            )}

            {activeTab === "promotion" && (
              <motion.div
                key="tab-promotion"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.25, ease: "easeOut" }}
                className="grid gap-4 md:grid-cols-2"
              >
                <div
                  className="rounded-[8px] p-4 space-y-2.5 text-[12px]"
                  style={{
                    backgroundColor: "var(--surface)",
                    border: "1px solid var(--border)",
                  }}
                >
                  <div
                    className="flex items-center gap-2 font-semibold"
                    style={{ color: "var(--text-primary)" }}
                  >
                    <ShieldCheck className="h-4 w-4" style={{ color: "var(--accent-primary)" }} />
                    Owner-CLI Governance & Promotion Gate
                  </div>
                  <p className="leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                    Browser clients can inspect experiment evaluations and promotion recommendations
                    read-only. Applying or approving a candidate configuration requires owner CLI
                    approval on the host.
                  </p>
                  <div
                    className="flex items-center gap-2 rounded-[6px] px-3 py-2 font-mono text-[11px]"
                    style={{
                      backgroundColor: "var(--bg)",
                      border: "1px solid var(--border)",
                      color: "var(--text-primary)",
                    }}
                  >
                    <Terminal className="h-3.5 w-3.5 shrink-0" />
                    <span>python -m evorag.rsi.cli promote --version v3_evolved</span>
                  </div>
                </div>

                <div
                  className="rounded-[8px] p-4 space-y-2 text-[12px]"
                  style={{
                    backgroundColor: "var(--surface)",
                    border: "1px solid var(--border)",
                  }}
                >
                  <div className="font-semibold" style={{ color: "var(--text-primary)" }}>
                    Pending Recommendations ({recommendations.length})
                  </div>
                  {recommendations.length > 0 ? (
                    recommendations.map((rec, i) => (
                      <div
                        key={i}
                        className="rounded-[6px] p-2.5 font-mono text-[11px]"
                        style={{
                          backgroundColor: "var(--bg)",
                          border: "1px solid var(--border)",
                          color: "var(--text-secondary)",
                        }}
                      >
                        {rec.candidate_fingerprint.slice(0, 12)} · {rec.expected_benefit}
                      </div>
                    ))
                  ) : (
                    <div style={{ color: "var(--text-tertiary)" }}>
                      No unapproved promotion recommendations in the current store.
                    </div>
                  )}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>
      </div>
    </div>
  );
}
