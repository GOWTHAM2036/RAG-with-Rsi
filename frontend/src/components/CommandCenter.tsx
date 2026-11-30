import { Fragment, useEffect, useMemo, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AlertCircle,
  ArrowUp,
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  FileText,
  PanelRightClose,
  SlidersHorizontal,
  Sparkles,
  Square,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import {
  DEMO_DATASET,
  api,
  findMatchingDemoRun,
  streamDemoRun,
} from "../api";
import type {
  AppearanceSettings,
  ConversationMessage,
  ConversationThread,
  DemoRecordedRun,
  DemoRetrievedChunk,
  InspectorPayload,
  ProvenanceGraphResponse,
  RAGResponse,
  RAGStreamEvent,
} from "../types";

function renderAnswerWithInlineCodeAndCitations(
  text: string,
  highlightedCitation: number | null,
  onSelectCitation: (citationNumber: number) => void
) {
  const parts = text.split(/(\[\d+\]|`[^`]+`)/g);
  return parts.map((part, idx) => {
    const citMatch = part.match(/^\[(\d+)\]$/);
    if (citMatch) {
      const num = Number(citMatch[1]);
      const isActive = highlightedCitation === num;
      return (
        <button
          key={idx}
          type="button"
          onClick={() => onSelectCitation(num)}
          title={`Inspect source [${num}]`}
          className="mx-0.5 inline-flex items-center rounded-[5px] px-1.5 py-0.5 font-mono text-[11px] font-medium align-baseline transition-colors"
          style={{
            backgroundColor: isActive ? "var(--primary)" : "var(--surface-secondary)",
            color: isActive ? "var(--primary-fg)" : "var(--text-secondary)",
          }}
        >
          [{num}]
        </button>
      );
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={idx}
          className="mx-0.5 rounded-[5px] px-1.5 py-0.5 font-mono text-[13px]"
          style={{
            backgroundColor: "var(--surface-secondary)",
            color: "var(--text-primary)",
          }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <Fragment key={idx}>{part}</Fragment>;
  });
}

export function CommandCenter({
  backendOnline,
  rsiStatus,
  readyStatus,
  demoRuns = DEMO_DATASET.runs,
  selectedRun,
  threads: propThreads,
  activeThreadId: propActiveThreadId,
  queuedDemoRun,
  onClearQueuedRun,
  onUpdateThreads,
  onSelectThread,
  onSelectRun,
  onOpenExplorer,
  onQueryCompleted,
  onInspect,
}: {
  backendOnline: boolean;
  ragStatus?: Record<string, unknown> | null;
  reflectionStatus?: Record<string, unknown> | null;
  rsiStatus?: Record<string, unknown> | null;
  readyStatus?: Record<string, unknown> | null;
  appearance?: AppearanceSettings;
  lastEvents?: string[];
  graph?: ProvenanceGraphResponse;
  demoRuns?: DemoRecordedRun[];
  selectedRun?: DemoRecordedRun | null;
  threads?: ConversationThread[];
  activeThreadId?: string;
  queuedDemoRun?: DemoRecordedRun | null;
  onClearQueuedRun?: () => void;
  onUpdateThreads?: Dispatch<SetStateAction<ConversationThread[]>>;
  onSelectThread?: (threadId: string) => void;
  onNewChat?: () => void;
  onRetryBackend?: () => void;
  onSelectRun?: (runId: string) => void;
  onOpenExplorer?: () => void;
  onQueryCompleted: (question: string, response: RAGResponse) => void;
  onInspect: (payload: InspectorPayload) => void;
}) {
  const initialRun = selectedRun ?? demoRuns[0] ?? null;

  // Fallback local state when rendered standalone in unit tests
  const [localThreads, setLocalThreads] = useState<ConversationThread[]>(() => [
    {
      id: "local-default",
      title: "New research session",
      createdAt: new Date().toISOString(),
      messages: [],
    },
  ]);
  const [localThreadId, setLocalThreadId] = useState("local-default");

  const threads = propThreads ?? localThreads;
  const setThreads = onUpdateThreads ?? setLocalThreads;
  const activeThreadId = propActiveThreadId ?? localThreadId;

  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectorTab, setInspectorTab] = useState<"sources" | "trace">("sources");

  const [question, setQuestion] = useState("");
  const [retrievalMode, setRetrievalMode] = useState<"hybrid" | "sparse" | "dense">(
    initialRun?.retrieval_mode ?? "hybrid"
  );
  const [strategy, setStrategy] = useState<"baseline" | "adaptive">(
    initialRun?.strategy ?? "adaptive"
  );
  const [reflect, setReflect] = useState(initialRun?.reflection_enabled ?? false);
  const [controlsOpen, setControlsOpen] = useState(false);

  const [streaming, setStreaming] = useState(false);
  const [streamingMsgId, setStreamingMsgId] = useState<string | null>(null);
  const [feedbackByMsgId, setFeedbackByMsgId] = useState<Record<string, "up" | "down" | null>>({});
  const [demoRunByMsgId, setDemoRunByMsgId] = useState<Record<string, DemoRecordedRun>>(() =>
    !backendOnline && initialRun ? { [`msg-a-${initialRun.id}`]: initialRun } : {}
  );
  const [error, setError] = useState<string | null>(null);
  const [expandedChunkId, setExpandedChunkId] = useState<string | null>(null);
  const [highlightedCitation, setHighlightedCitation] = useState<number | null>(null);
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);
  const [inspectedMsgId, setInspectedMsgId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const scrollEndRef = useRef<HTMLDivElement>(null);

  const activeThread = useMemo(
    () => threads.find((t) => t.id === activeThreadId) ?? threads[0] ?? null,
    [threads, activeThreadId]
  );

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView?.({ behavior: "smooth", block: "end" });
  }, [activeThread?.messages.length, streaming]);

  // Execute a recorded run triggered from the unified sidebar
  useEffect(() => {
    if (!queuedDemoRun) return;
    const run = queuedDemoRun;
    onClearQueuedRun?.();
    void executeRun(run.query, run);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [queuedDemoRun]);

  const latestAssistantMsg = useMemo(() => {
    if (!activeThread) return null;
    if (inspectedMsgId) {
      const found = activeThread.messages.find((m) => m.id === inspectedMsgId);
      if (found) return found;
    }
    const assistants = activeThread.messages.filter((m) => m.role === "assistant");
    return assistants[assistants.length - 1] ?? null;
  }, [activeThread, inspectedMsgId]);

  const activeResult = latestAssistantMsg?.response ?? null;
  const hasMessages = Boolean(activeThread && activeThread.messages.length > 0);
  const activeDemoRun = useMemo(() => {
    if (!hasMessages) return null;
    if (latestAssistantMsg && demoRunByMsgId[latestAssistantMsg.id]) {
      return demoRunByMsgId[latestAssistantMsg.id];
    }
    if (!backendOnline && latestAssistantMsg?.response?.trace_id) {
      return (
        demoRuns.find((r) => r.trace_id === latestAssistantMsg.response?.trace_id) ??
        initialRun
      );
    }
    return !backendOnline ? initialRun : null;
  }, [hasMessages, latestAssistantMsg, demoRunByMsgId, backendOnline, demoRuns, initialRun]);

  useEffect(() => {
    if (!hasMessages) {
      setInspectorOpen(false);
      setHighlightedCitation(null);
      setExpandedChunkId(null);
    }
  }, [hasMessages, activeThreadId]);

  const sources = useMemo<DemoRetrievedChunk[]>(() => {
    if (activeDemoRun?.retrieved_chunks?.length) return activeDemoRun.retrieved_chunks;
    if (!activeResult) return [];
    const seen = new Set<string>();
    const out: DemoRetrievedChunk[] = [];
    for (const c of activeResult.citations) {
      if (seen.has(c.chunk_id)) continue;
      seen.add(c.chunk_id);
      out.push({
        chunk_id: c.chunk_id,
        doc_name: c.document_id || "Document",
        document_id: c.document_id,
        snippet: c.excerpt || "Retrieved chunk",
        score: 0.85,
        rank: out.length + 1,
        dense_score: null,
        bm25_score: null,
        rrf_score: null,
      });
    }
    return out;
  }, [activeDemoRun, activeResult]);

  const stageLatencies = useMemo(() => {
    if (activeDemoRun?.stage_latencies) {
      return Object.entries(activeDemoRun.stage_latencies).filter(
        (entry): entry is [string, number] => typeof entry[1] === "number"
      );
    }
    const timings = activeResult?.metrics as Record<string, number> | undefined;
    if (timings) {
      return Object.entries(timings).filter(
        (entry): entry is [string, number] => typeof entry[1] === "number"
      );
    }
    return [];
  }, [activeDemoRun, activeResult]);

  const updateAssistantMessage = (
    threadId: string,
    assistantMsgId: string,
    updater: (msg: ConversationMessage) => ConversationMessage
  ) => {
    setThreads((prev) =>
      prev.map((t) =>
        t.id !== threadId
          ? t
          : {
              ...t,
              messages: t.messages.map((m) => (m.id === assistantMsgId ? updater(m) : m)),
            }
      )
    );
  };

  const handleClearCurrentThread = () => {
    abortRef.current?.abort();
    setStreaming(false);
    setStreamingMsgId(null);
    setError(null);
    setQuestion("");
    setHighlightedCitation(null);
    setExpandedChunkId(null);
    setInspectedMsgId(null);
    setInspectorOpen(false);
    if (!activeThread) return;
    setThreads((prev) =>
      prev.map((t) =>
        t.id === activeThread.id
          ? { ...t, title: "New research session", messages: [] }
          : t
      )
    );
  };

  const executeRun = async (overrideQuery?: string, overrideRun?: DemoRecordedRun) => {
    const qText = (overrideRun?.query ?? overrideQuery ?? question).trim();
    if (!qText || !activeThread) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const now = new Date().toISOString();
    const userMsgId = `u-${Date.now()}`;
    const assistantMsgId = `a-${Date.now() + 1}`;
    const targetThreadId = activeThread.id;

    const userMsg: ConversationMessage = {
      id: userMsgId,
      role: "user",
      content: qText,
      timestamp: now,
      isDemo: !backendOnline,
    };
    const assistantPlaceholder: ConversationMessage = {
      id: assistantMsgId,
      role: "assistant",
      content: "",
      timestamp: now,
      isDemo: !backendOnline,
    };

    setThreads((prev) =>
      prev.map((t) =>
        t.id !== targetThreadId
          ? t
          : {
              ...t,
              title: t.messages.length === 0 ? qText.slice(0, 64) : t.title,
              messages: [...t.messages, userMsg, assistantPlaceholder],
            }
      )
    );
    onSelectThread?.(targetThreadId);
    if (!propActiveThreadId) setLocalThreadId(targetThreadId);

    if (!overrideRun && !overrideQuery) {
      setQuestion("");
    }
    setControlsOpen(false);
    setError(null);
    setStreaming(true);
    setStreamingMsgId(assistantMsgId);
    setHighlightedCitation(null);
    setExpandedChunkId(null);
    setInspectedMsgId(assistantMsgId);

    if (overrideRun) {
      setRetrievalMode(overrideRun.retrieval_mode);
      setStrategy(overrideRun.strategy);
      setReflect(overrideRun.reflection_enabled);
      onSelectRun?.(overrideRun.id);
    }

    if (!backendOnline) {
      const targetRun = overrideRun ?? findMatchingDemoRun(qText);
      setDemoRunByMsgId((prev) => ({ ...prev, [assistantMsgId]: targetRun }));
      onSelectRun?.(targetRun.id);
      await streamDemoRun(
        targetRun,
        (ev: RAGStreamEvent) => {
          if (abortRef.current !== controller || controller.signal.aborted) return;
          if (ev.event === "token" && ev.detail) {
            updateAssistantMessage(targetThreadId, assistantMsgId, (m) => ({
              ...m,
              content: m.content + ev.detail,
            }));
          }
          if (ev.response) {
            updateAssistantMessage(targetThreadId, assistantMsgId, (m) => ({
              ...m,
              content: ev.response?.answer ?? m.content,
              response: ev.response,
            }));
            onQueryCompleted(qText, ev.response);
          }
        },
        controller.signal
      );
      if (abortRef.current === controller) {
        abortRef.current = null;
        setStreaming(false);
        setStreamingMsgId(null);
      }
      return;
    }

    try {
      await api.streamRagQuery(
        {
          question: qText,
          strategy,
          retrieval_mode: retrievalMode,
          reflection_enabled: reflect,
          include_citations: true,
          include_metrics: true,
        },
        (ev: RAGStreamEvent) => {
          if (abortRef.current !== controller || controller.signal.aborted) return;
          if (ev.event === "token" && ev.detail) {
            updateAssistantMessage(targetThreadId, assistantMsgId, (m) => ({
              ...m,
              content: m.content + ev.detail,
            }));
          }
          if (ev.response) {
            updateAssistantMessage(targetThreadId, assistantMsgId, (m) => ({
              ...m,
              content: ev.response?.answer ?? m.content,
              response: ev.response,
            }));
            onQueryCompleted(qText, ev.response);
          }
          if (ev.event === "error") {
            setError(ev.detail || "Query execution failed.");
          }
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setError(err instanceof Error ? err.message : "Query execution failed.");
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setStreaming(false);
        setStreamingMsgId(null);
      }
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setStreaming(false);
    setStreamingMsgId(null);
  };

  const handleSelectCitation = (msgId: string, citationNumber: number) => {
    setInspectedMsgId(msgId);
    setHighlightedCitation(citationNumber);
    setInspectorOpen(true);
    setInspectorTab("sources");
    const target = sources[citationNumber - 1];
    if (target) {
      setExpandedChunkId(target.chunk_id);
      onInspect({
        kind: "chunk",
        title: target.doc_name,
        provenance: backendOnline ? "live" : "demo",
        summary: `Rank #${target.rank} · Score ${target.score.toFixed(2)}`,
        fields: {
          chunk_id: target.chunk_id,
          document_id: target.document_id,
          score: target.score,
          rank: target.rank,
        },
      });
    }
  };

  const handleCopy = (msgId: string, text: string) => {
    if (!text) return;
    navigator.clipboard?.writeText(text).catch(() => undefined);
    setCopiedMsgId(msgId);
    window.setTimeout(() => setCopiedMsgId(null), 1500);
  };

  return (
    <div className="flex h-full min-h-0 w-full overflow-hidden">
      {/* Main Conversational Column */}
      <div className="relative flex min-h-0 min-w-0 flex-1 flex-col">
        {/* Quiet Contextual Top Bar */}
        <div className="flex h-11 shrink-0 items-center justify-between gap-3 px-6">
          <div className="flex min-w-0 items-center gap-2.5">
            <span
              className="truncate text-[13px] font-medium"
              style={{ color: "var(--text-secondary)" }}
            >
              {hasMessages ? activeThread?.title : "New research session"}
            </span>
            {!backendOnline && (
              <span
                className="shrink-0 text-[11px]"
                style={{ color: "var(--text-secondary)" }}
              >
                Recorded demo
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            {hasMessages && (
              <button
                type="button"
                onClick={handleClearCurrentThread}
                className="rounded-[6px] px-2 py-1 text-[12px] transition-colors hover:opacity-80"
                style={{ color: "var(--text-secondary)" }}
              >
                Clear
              </button>
            )}
            {sources.length > 0 && (
              <button
                type="button"
                onClick={() => setInspectorOpen((v) => !v)}
                aria-label={inspectorOpen ? "Close source inspector" : "Open source inspector"}
                className="inline-flex items-center gap-1.5 rounded-[8px] px-2.5 py-1 text-[12px] font-medium transition-colors"
                style={{
                  backgroundColor: inspectorOpen ? "var(--surface-secondary)" : "var(--surface)",
                  border: "1px solid var(--border)",
                  color: "var(--text-primary)",
                }}
              >
                <BookOpen className="h-3.5 w-3.5" style={{ color: "var(--primary)" }} />
                <span>Sources ({sources.length})</span>
              </button>
            )}
          </div>
        </div>

        {/* Independently Scrollable Message Stream */}
        <div className="min-h-0 flex-1 overflow-y-auto px-6 pb-36 pt-4">
          <div className="mx-auto max-w-[720px]">
            {!hasMessages ? (
              <motion.div
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.35, ease: "easeOut" }}
                className="flex min-h-[52vh] flex-col items-center justify-center py-8 text-center"
              >
                <motion.div
                  initial={{ scale: 0.9, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  transition={{ duration: 0.3, delay: 0.05 }}
                  className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl backdrop-blur-md border border-white/20"
                  style={{
                    backgroundColor: "var(--surface-secondary)",
                    color: "var(--primary)",
                  }}
                >
                  <Sparkles className="h-5 w-5" />
                </motion.div>
                <h1
                  className="text-[24px] font-medium tracking-tight"
                  style={{ color: "var(--text-primary)" }}
                >
                  What would you like to research?
                </h1>
                <p
                  className="mt-2 max-w-md text-[14px]"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Ask grounded questions across your indexed documents with inline citations and
                  execution traces.
                </p>

                <div className="mt-8 grid w-full max-w-[700px] gap-3 sm:grid-cols-3 text-left">
                  {demoRuns.slice(0, 3).map((run, idx) => (
                    <motion.button
                      key={run.id}
                      type="button"
                      initial={{ opacity: 0, y: 12 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ duration: 0.25, delay: 0.08 + idx * 0.06, ease: "easeOut" }}
                      whileTap={{ scale: 0.98 }}
                      onClick={() => void executeRun(run.query, run)}
                      className="suggestion-card group rounded-[12px] p-3.5 text-left"
                    >
                      <div
                        className="text-[13px] font-medium leading-snug line-clamp-2"
                        style={{ color: "var(--text-primary)" }}
                      >
                        {run.query}
                      </div>
                      <div className="mt-2.5 flex items-center justify-between gap-2 text-[11px]">
                        <span
                          className="rounded-full px-2 py-0.5 font-medium capitalize"
                          style={{
                            backgroundColor: "var(--accent-soft)",
                            color: "var(--accent-text)",
                          }}
                        >
                          {run.retrieval_mode} Retrieval
                        </span>
                        <span
                          className="font-mono"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          {run.total_latency_ms} ms
                        </span>
                      </div>
                    </motion.button>
                  ))}
                </div>
              </motion.div>
            ) : (
              <div className="space-y-8">
                {activeThread?.messages.map((msg) => {
                  if (msg.role === "user") {
                    return (
                      <div key={msg.id} className="flex justify-end">
                        <div
                          className="max-w-[82%] rounded-2xl px-4 py-2.5 text-[14.5px] leading-relaxed"
                          style={{
                            backgroundColor: "var(--surface-secondary)",
                            color: "var(--text-primary)",
                          }}
                        >
                          {msg.content}
                        </div>
                      </div>
                    );
                  }

                  const msgDemo = demoRunByMsgId[msg.id];
                  const isStreamingThis = streaming && streamingMsgId === msg.id;
                  const msgLatency = msgDemo?.total_latency_ms;
                  const msgConfig = msgDemo?.config_version ?? "v3_evolved";
                  const msgCitationsCount =
                    msgDemo?.retrieved_chunks?.length ?? msg.response?.citations.length ?? 0;
                  const feedback = feedbackByMsgId[msg.id] ?? null;

                  return (
                    <article
                      key={msg.id}
                      onClick={() => setInspectedMsgId(msg.id)}
                      className="space-y-3"
                    >
                      {/* Subtle Author Line */}
                      <div className="flex items-center gap-2 text-[12px]">
                        <span
                          className="font-semibold tracking-tight"
                          style={{ color: "var(--primary)" }}
                        >
                          EvoRAG
                        </span>
                        <span
                          className="font-mono text-[11px]"
                          style={{ color: "var(--text-muted)" }}
                        >
                          {msgConfig}
                        </span>
                        {isStreamingThis && (
                          <span
                            className="text-[11px]"
                            style={{ color: "var(--accent)" }}
                          >
                            thinking...
                          </span>
                        )}
                      </div>

                      {/* Natural Editorial Prose (Unboxed) */}
                      <div
                        className="text-[15px] leading-[1.72] whitespace-pre-wrap"
                        style={{ color: "var(--text-primary)" }}
                      >
                        {msg.content ? (
                          renderAnswerWithInlineCodeAndCitations(
                            msg.content,
                            latestAssistantMsg?.id === msg.id ? highlightedCitation : null,
                            (num) => handleSelectCitation(msg.id, num)
                          )
                        ) : (
                          <span style={{ color: "var(--text-muted)" }}>
                            Retrieving evidence and synthesizing grounded response...
                          </span>
                        )}
                        {isStreamingThis && (
                          <span
                            className="ml-1 inline-block h-4 w-1.5 align-middle animate-pulse"
                            style={{ backgroundColor: "var(--primary)" }}
                          />
                        )}
                      </div>

                      {/* Quiet Action & Contextual Trace Row */}
                      {!isStreamingThis && msg.content && (
                        <div
                          className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[12px]"
                          style={{ color: "var(--text-muted)" }}
                        >
                          <div className="flex items-center gap-3">
                            {msgCitationsCount > 0 && (
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setInspectedMsgId(msg.id);
                                  setInspectorOpen(true);
                                  setInspectorTab("sources");
                                }}
                                className="inline-flex items-center gap-1 font-medium transition-colors hover:opacity-80"
                                style={{ color: "var(--text-secondary)" }}
                              >
                                <BookOpen className="h-3.5 w-3.5" />
                                <span>{msgCitationsCount} sources</span>
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setInspectedMsgId(msg.id);
                                setInspectorOpen(true);
                                setInspectorTab("trace");
                              }}
                              className="inline-flex items-center gap-1 transition-colors hover:opacity-80"
                              style={{ color: "var(--text-muted)" }}
                            >
                              <Activity className="h-3.5 w-3.5" />
                              <span>
                                Trace
                                {typeof msgLatency === "number"
                                  ? ` · ${Math.round(msgLatency)} ms`
                                  : ""}
                              </span>
                            </button>
                          </div>

                          <div className="flex items-center gap-1">
                            <button
                              type="button"
                              aria-label="Copy answer"
                              onClick={(e) => {
                                e.stopPropagation();
                                handleCopy(msg.id, msg.content);
                              }}
                              className="rounded-[6px] p-1 transition-colors hover:opacity-80"
                              style={{
                                color:
                                  copiedMsgId === msg.id ? "var(--primary)" : "var(--text-muted)",
                              }}
                            >
                              {copiedMsgId === msg.id ? (
                                <Check className="h-3.5 w-3.5" />
                              ) : (
                                <Copy className="h-3.5 w-3.5" />
                              )}
                            </button>
                            <button
                              type="button"
                              aria-label="Helpful"
                              onClick={(e) => {
                                e.stopPropagation();
                                setFeedbackByMsgId((prev) => ({
                                  ...prev,
                                  [msg.id]: feedback === "up" ? null : "up",
                                }));
                              }}
                              className="rounded-[6px] p-1 transition-colors hover:opacity-80"
                              style={{
                                color: feedback === "up" ? "var(--primary)" : "var(--text-muted)",
                              }}
                            >
                              <ThumbsUp className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              aria-label="Not helpful"
                              onClick={(e) => {
                                e.stopPropagation();
                                setFeedbackByMsgId((prev) => ({
                                  ...prev,
                                  [msg.id]: feedback === "down" ? null : "down",
                                }));
                              }}
                              className="rounded-[6px] p-1 transition-colors hover:opacity-80"
                              style={{
                                color: feedback === "down" ? "var(--error)" : "var(--text-muted)",
                              }}
                            >
                              <ThumbsDown className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </div>
                      )}
                    </article>
                  );
                })}

                {error && (
                  <div
                    role="alert"
                    className="flex items-center gap-2 rounded-[10px] px-3.5 py-2.5 text-[13px]"
                    style={{
                      backgroundColor: "var(--error-soft)",
                      color: "var(--error)",
                    }}
                  >
                    <AlertCircle className="h-4 w-4 shrink-0" />
                    <span>{error}</span>
                  </div>
                )}

                <div ref={scrollEndRef} />
              </div>
            )}
          </div>
        </div>

        {/* Floating Bottom Glass Message Composer */}
        <div className="pointer-events-none absolute inset-x-0 bottom-0 px-6 pb-5 pt-4">
          <div className="pointer-events-auto relative mx-auto max-w-[720px]">
            <AnimatePresence>
              {controlsOpen && (
                <motion.div
                  initial={{ opacity: 0, height: 0, y: 8 }}
                  animate={{ opacity: 1, height: "auto", y: 0 }}
                  exit={{ opacity: 0, height: 0, y: 8 }}
                  transition={{ duration: 0.2, ease: "easeOut" }}
                  className="mb-2.5 overflow-hidden rounded-xl backdrop-blur-lg border border-white/20"
                  style={{
                    backgroundColor: "var(--surface)",
                    borderColor: "var(--border-strong)",
                    boxShadow: "var(--shadow-float)",
                    color: "var(--text-secondary)",
                  }}
                >
                  <div className="flex flex-wrap items-center gap-4 px-4 py-2.5 text-[12px]">
                    <label className="flex items-center gap-2">
                      <span>Retrieval</span>
                      <select
                        value={retrievalMode}
                        onChange={(e) =>
                          setRetrievalMode(e.target.value as "hybrid" | "sparse" | "dense")
                        }
                        className="rounded-[6px] px-2 py-1 text-[12px] outline-none"
                        style={{
                          backgroundColor: "var(--bg)",
                          border: "1px solid var(--border)",
                          color: "var(--text-primary)",
                        }}
                      >
                        <option value="hybrid">Hybrid (Dense + BM25)</option>
                        <option value="dense">Dense</option>
                        <option value="sparse">Sparse BM25</option>
                      </select>
                    </label>
                    <label className="flex items-center gap-2">
                      <span>Strategy</span>
                      <select
                        value={strategy}
                        onChange={(e) => setStrategy(e.target.value as "baseline" | "adaptive")}
                        className="rounded-[6px] px-2 py-1 text-[12px] outline-none"
                        style={{
                          backgroundColor: "var(--bg)",
                          border: "1px solid var(--border)",
                          color: "var(--text-primary)",
                        }}
                      >
                        <option value="adaptive">Adaptive</option>
                        <option value="baseline">Baseline</option>
                      </select>
                    </label>
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={reflect}
                        style={{ accentColor: "var(--primary)" }}
                        onChange={(e) => setReflect(e.target.checked)}
                      />
                      <span>Self-reflection</span>
                    </label>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            <div
              className="composer-ring flex flex-col gap-2 rounded-2xl px-4 py-3 transition-shadow"
              style={{
                backgroundColor: "var(--surface)",
                border: "1px solid var(--border)",
                boxShadow: "var(--shadow-float)",
              }}
            >
              <textarea
                aria-label="Ask a grounded question"
                rows={1}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void executeRun();
                  }
                }}
                placeholder="Ask a grounded question..."
                className="min-h-[28px] max-h-36 w-full resize-none bg-transparent text-[14.5px] leading-relaxed outline-none"
                style={{ color: "var(--text-primary)" }}
              />

              <div className="flex items-center justify-between gap-2 pt-1">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    aria-label="Retrieval settings"
                    onClick={() => setControlsOpen((v) => !v)}
                    className="inline-flex items-center gap-1.5 rounded-[8px] px-2.5 py-1 text-[12px] transition-colors"
                    style={{
                      backgroundColor: controlsOpen ? "var(--surface-secondary)" : "transparent",
                      color: "var(--text-muted)",
                    }}
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5" />
                    <span className="capitalize" style={{ color: "var(--text-secondary)" }}>{retrievalMode}</span>
                    <span style={{ color: "var(--text-secondary)" }}>·</span>
                    <span className="capitalize" style={{ color: "var(--text-secondary)" }}>{strategy}</span>
                  </button>
                </div>

                {streaming ? (
                  <motion.button
                    type="button"
                    whileTap={{ scale: 0.97 }}
                    onClick={handleStop}
                    className="inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-[12px] font-medium"
                    style={{
                      backgroundColor: "var(--surface-secondary)",
                      color: "var(--text-primary)",
                    }}
                  >
                    <Square className="h-3 w-3" />
                    Stop
                  </motion.button>
                ) : (
                  <motion.button
                    type="button"
                    aria-label="Run"
                    whileHover={{ scale: 1.05 }}
                    whileTap={{ scale: 0.97 }}
                    onClick={() => void executeRun()}
                    disabled={!question.trim()}
                    className="primary-action-btn inline-flex h-8 w-8 items-center justify-center rounded-xl"
                  >
                    <ArrowUp className="h-4 w-4" />
                  </motion.button>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Collapsible Right Source & Execution Trace Inspector */}
      <AnimatePresence>
        {inspectorOpen && (
          <motion.aside
            aria-label="Source and trace inspector"
            initial={{ opacity: 0, width: 0 }}
            animate={{ opacity: 1, width: 328 }}
            exit={{ opacity: 0, width: 0 }}
            transition={{ duration: 0.25, ease: "easeOut" }}
            className="hidden md:flex shrink-0 flex-col min-h-0 overflow-hidden backdrop-blur-md"
            style={{
              backgroundColor: "var(--surface)",
              borderLeft: "1px solid var(--border)",
            }}
          >
          <div
            className="flex h-11 shrink-0 items-center justify-between px-3.5"
            style={{ borderBottom: "1px solid var(--border)" }}
          >
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => setInspectorTab("sources")}
                className="rounded-[7px] px-2.5 py-1 text-[12px] font-medium transition-colors"
                style={{
                  backgroundColor:
                    inspectorTab === "sources" ? "var(--surface-secondary)" : "transparent",
                  color:
                    inspectorTab === "sources" ? "var(--text-primary)" : "var(--text-muted)",
                }}
              >
                Sources ({sources.length})
              </button>
              <button
                type="button"
                onClick={() => setInspectorTab("trace")}
                className="rounded-[7px] px-2.5 py-1 text-[12px] font-medium transition-colors"
                style={{
                  backgroundColor:
                    inspectorTab === "trace" ? "var(--surface-secondary)" : "transparent",
                  color:
                    inspectorTab === "trace" ? "var(--text-primary)" : "var(--text-muted)",
                }}
              >
                Trace
              </button>
            </div>
            <div className="flex items-center gap-1.5">
              {onOpenExplorer && (
                <button
                  type="button"
                  onClick={onOpenExplorer}
                  className="inline-flex items-center gap-0.5 text-[11px] font-medium"
                  style={{ color: "var(--primary)" }}
                >
                  Graph
                  <ArrowUpRight className="h-3 w-3" />
                </button>
              )}
              <button
                type="button"
                aria-label="Collapse inspector"
                onClick={() => setInspectorOpen(false)}
                className="rounded-[6px] p-1"
                style={{ color: "var(--text-muted)" }}
              >
                <PanelRightClose className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto px-3.5 py-2">
            {inspectorTab === "sources" ? (
              sources.length > 0 ? (
                <div className="divide-y" style={{ borderColor: "var(--border)" }}>
                  {sources.map((chunk) => {
                    const isExpanded = expandedChunkId === chunk.chunk_id;
                    const isHighlighted = highlightedCitation === chunk.rank;
                    return (
                      <div
                        key={chunk.chunk_id}
                        className="py-3 text-[12px]"
                        style={{
                          backgroundColor: isHighlighted ? "var(--surface-secondary)" : "transparent",
                          borderRadius: isHighlighted ? "8px" : undefined,
                          paddingLeft: isHighlighted ? "10px" : undefined,
                          paddingRight: isHighlighted ? "10px" : undefined,
                        }}
                      >
                        <button
                          type="button"
                          onClick={() => {
                            setExpandedChunkId(isExpanded ? null : chunk.chunk_id);
                            setHighlightedCitation(chunk.rank);
                            onInspect({
                              kind: "chunk",
                              title: chunk.doc_name,
                              provenance: backendOnline ? "live" : "demo",
                              summary: `Rank #${chunk.rank} · Score ${chunk.score.toFixed(2)}`,
                              fields: {
                                chunk_id: chunk.chunk_id,
                                document_id: chunk.document_id,
                                score: chunk.score,
                                rank: chunk.rank,
                              },
                            });
                          }}
                          className="flex w-full items-center justify-between gap-2 text-left"
                        >
                          <div className="flex min-w-0 items-center gap-1.5">
                            <FileText
                              className="h-3.5 w-3.5 shrink-0"
                              style={{ color: "var(--primary)" }}
                            />
                            <span
                              className="truncate font-medium"
                              style={{ color: "var(--text-primary)" }}
                            >
                              [{chunk.rank}] {chunk.doc_name}
                            </span>
                          </div>
                          <div className="flex items-center gap-1.5 shrink-0">
                            <span
                              className="font-mono text-[11px]"
                              style={{ color: "var(--text-muted)" }}
                            >
                              {chunk.score.toFixed(2)}
                            </span>
                            {isExpanded ? (
                              <ChevronDown className="h-3.5 w-3.5" />
                            ) : (
                              <ChevronRight className="h-3.5 w-3.5" />
                            )}
                          </div>
                        </button>
                        <p
                          className={`mt-1.5 text-[12px] leading-relaxed ${
                            isExpanded ? "" : "line-clamp-3"
                          }`}
                          style={{ color: "var(--text-secondary)" }}
                        >
                          {chunk.snippet}
                        </p>
                        {isExpanded && (
                          <div
                            className="mt-2 font-mono text-[10px]"
                            style={{ color: "var(--text-muted)" }}
                          >
                            {chunk.chunk_id}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div
                  className="py-10 text-center text-[12px]"
                  style={{ color: "var(--text-muted)" }}
                >
                  Run a query to inspect retrieved evidence chunks.
                </div>
              )
            ) : (
              <div className="space-y-5 py-3 text-[12px]">
                <div className="space-y-2.5">
                  <div
                    className="text-[11px] font-medium tracking-wide"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Stage Latency Breakdown
                  </div>
                  {stageLatencies.length > 0 ? (
                    <div className="space-y-2">
                      {stageLatencies.map(([stage, ms]) => (
                        <div key={stage} className="space-y-1">
                          <div className="flex justify-between text-[11px]">
                            <span style={{ color: "var(--text-secondary)" }}>{stage}</span>
                            <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                              {Math.round(ms)} ms
                            </span>
                          </div>
                          <div
                            className="h-1.5 w-full overflow-hidden rounded-full"
                            style={{ backgroundColor: "var(--surface-secondary)" }}
                          >
                            <div
                              className="h-full rounded-full"
                              style={{
                                width: `${Math.min(100, Math.max(4, (ms / 420) * 100))}%`,
                                backgroundColor: "var(--primary)",
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div style={{ color: "var(--text-muted)" }}>
                      No stage trace recorded for this message yet.
                    </div>
                  )}
                </div>

                {activeDemoRun && (
                  <div
                    className="space-y-1.5 pt-3"
                    style={{ borderTop: "1px solid var(--border)" }}
                  >
                    <div
                      className="text-[11px] font-medium tracking-wide"
                      style={{ color: "var(--text-muted)" }}
                    >
                      Run Metadata
                    </div>
                    <div className="flex justify-between">
                      <span style={{ color: "var(--text-secondary)" }}>Config</span>
                      <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                        {activeDemoRun.config_version}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span style={{ color: "var(--text-secondary)" }}>Retrieval</span>
                      <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                        {activeDemoRun.retrieval_mode}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span style={{ color: "var(--text-secondary)" }}>Strategy</span>
                      <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                        {activeDemoRun.strategy}
                      </span>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          <div
            className="shrink-0 px-3.5 py-2.5 text-[11px] space-y-1"
            style={{
              borderTop: "1px solid var(--border)",
              color: "var(--text-muted)",
            }}
          >
            <div className="flex justify-between">
              <span>Mode</span>
              <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                {backendOnline ? String(readyStatus?.status ?? "Live") : "Recorded demo"}
              </span>
            </div>
            <div className="flex justify-between">
              <span>RSI cycles</span>
              <span className="font-mono" style={{ color: "var(--text-primary)" }}>
                {backendOnline
                  ? String(rsiStatus?.total_cycles ?? 0)
                  : DEMO_DATASET.rsi_cycle_history.length - 1}
              </span>
            </div>
          </div>
        </motion.aside>
        )}
      </AnimatePresence>
    </div>
  );
}
