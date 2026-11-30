import { useEffect, useMemo, useRef, useState, type Dispatch, type SetStateAction } from "react";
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
  Sparkles,
  Square,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import {
  DEMO_DATASET,
  api,
  handleDemoCapabilityQuery,
  streamDemoRun,
} from "../api";
import { StreamingMessage } from "./StreamingMessage";
import type {
  AppearanceSettings,
  ChatMode,
  ConversationMessage,
  ConversationThread,
  DemoRecordedRun,
  DemoRetrievedChunk,
  InspectorPayload,
  ProvenanceGraphResponse,
  RAGResponse,
  RAGStreamEvent,
} from "../types";

interface GlassSelectOption<T extends string> {
  value: T;
  label: string;
}

function GlassSelectPill<T extends string>({
  label,
  value,
  options,
  isLight,
  onChange,
}: {
  label: string;
  value: T;
  options: readonly GlassSelectOption<T>[];
  isLight: boolean;
  onChange: (next: T) => void;
}) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const activeOption = options.find((o) => o.value === value) ?? options[0];

  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={`${label}: ${activeOption.label}`}
        onClick={() => setOpen((v) => !v)}
        className={
          isLight
            ? "bg-neutral-100 hover:bg-neutral-200/80 border border-neutral-200 text-neutral-700 text-xs px-2.5 py-1 rounded-full flex items-center gap-1.5 transition-colors"
            : "bg-neutral-800/60 hover:bg-neutral-800/90 border border-white/10 hover:border-emerald-500/30 px-3 py-1.5 rounded-full text-xs text-neutral-200 flex items-center gap-2 transition-all"
        }
      >
        <span className={isLight ? "text-neutral-500" : "text-neutral-400"}>{label}:</span>
        <span className={isLight ? "font-medium text-neutral-800" : "font-medium text-neutral-100"}>
          {activeOption.label}
        </span>
        <ChevronDown
          className={`h-3.5 w-3.5 transition-transform duration-200 ${
            isLight ? "text-neutral-500" : "text-neutral-400"
          } ${open ? "rotate-180" : ""}`}
        />
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            role="listbox"
            aria-label={label}
            initial={{ opacity: 0, scale: 0.95, y: 6 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.95, y: 6 }}
            transition={{ duration: 0.15, ease: "easeOut" }}
            className={`absolute bottom-full left-0 mb-2 min-w-[180px] rounded-xl p-1.5 z-50 backdrop-blur-xl ${
              isLight
                ? "bg-white/95 border border-neutral-200 shadow-xl"
                : "bg-[#0c120f]/95 border border-white/10 shadow-2xl"
            }`}
          >
            {options.map((opt) => {
              const selected = opt.value === value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  role="option"
                  aria-selected={selected}
                  onClick={() => {
                    onChange(opt.value);
                    setOpen(false);
                  }}
                  className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 cursor-pointer text-xs transition-colors ${
                    isLight
                      ? selected
                        ? "bg-emerald-50 text-emerald-700 font-medium"
                        : "text-neutral-700 hover:bg-neutral-100 hover:text-neutral-900"
                      : selected
                      ? "bg-emerald-500/15 text-emerald-300 font-medium"
                      : "text-neutral-200 hover:bg-emerald-500/15 hover:text-emerald-300"
                  }`}
                >
                  <span>{opt.label}</span>
                  {selected && (
                    <Check
                      className={`h-3.5 w-3.5 ${
                        isLight ? "text-emerald-600" : "text-emerald-400"
                      }`}
                    />
                  )}
                </button>
              );
            })}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export function CommandCenter({
  backendOnline,
  workspaceMode: propWorkspaceMode,
  colorTheme = "light",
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
  workspaceMode?: "live" | "demo";
  colorTheme?: "light" | "dark";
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
  const [chatMode, setChatMode] = useState<ChatMode>("auto");
  const [reflect, setReflect] = useState(initialRun?.reflection_enabled ?? false);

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

  const lastMsgContent = activeThread?.messages[activeThread.messages.length - 1]?.content;
  useEffect(() => {
    scrollEndRef.current?.scrollIntoView?.({ behavior: "smooth", block: "end" });
  }, [activeThread?.messages.length, lastMsgContent, streaming]);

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
    setError(null);
    setStreaming(true);
    setStreamingMsgId(assistantMsgId);
    setHighlightedCitation(null);
    setExpandedChunkId(null);
    setInspectedMsgId(assistantMsgId);

    const effectiveMode = propWorkspaceMode ?? (backendOnline ? "live" : "demo");

    if (overrideRun) {
      setRetrievalMode(overrideRun.retrieval_mode);
      setStrategy(overrideRun.strategy);
      setReflect(overrideRun.reflection_enabled);
      setDemoRunByMsgId((prev) => ({ ...prev, [assistantMsgId]: overrideRun }));
      onSelectRun?.(overrideRun.id);
      await streamDemoRun(
        overrideRun,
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
        controller.signal,
        (partialAnswer: string) => {
          if (abortRef.current !== controller || controller.signal.aborted) return;
          updateAssistantMessage(targetThreadId, assistantMsgId, (m) => ({
            ...m,
            content: partialAnswer,
          }));
        }
      );
      if (abortRef.current === controller) {
        abortRef.current = null;
        setStreaming(false);
        setStreamingMsgId(null);
      }
      return;
    }

    if (effectiveMode === "demo") {
      const demoResp = handleDemoCapabilityQuery(qText, retrievalMode, strategy);
      updateAssistantMessage(targetThreadId, assistantMsgId, (m) => ({
        ...m,
        content: demoResp.answer,
        isDemo: demoResp.grounding_type !== "conversational",
        response: demoResp,
      }));
      onQueryCompleted(qText, demoResp);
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
          conversation_id: targetThreadId,
          strategy,
          retrieval_mode: retrievalMode,
          reflection_enabled: reflect,
          chat_mode: chatMode,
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
          if (ev.event === "error" || ev.event === "failed" || ev.error) {
            const errText = ev.error || ev.detail || "Query execution failed.";
            setError(errText);
            updateAssistantMessage(targetThreadId, assistantMsgId, (m) => ({
              ...m,
              content: m.content || `Request failed: ${errText}`,
              error: errText,
            }));
          }
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        const errText = err instanceof Error ? err.message : "Query execution failed.";
        setError(errText);
        updateAssistantMessage(targetThreadId, assistantMsgId, (m) => ({
          ...m,
          content: m.content || `Request failed: ${errText}`,
          error: errText,
        }));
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
                        {msg.response?.grounding_type !== "conversational" && (
                          <span
                            className="font-mono text-[11px]"
                            style={{ color: "var(--text-muted)" }}
                          >
                            {msgConfig}
                          </span>
                        )}
                        {msg.response?.grounding_type && (
                          <span
                            className="rounded-full px-2 py-0.5 text-[10px] font-medium"
                            style={{
                              backgroundColor: "var(--accent-soft)",
                              color: "var(--accent)",
                            }}
                          >
                            {msg.response.grounding_type === "conversational"
                              ? "Conversational"
                              : msg.response.grounding_type === "system_info"
                              ? "System information"
                              : msg.response.grounding_type === "general_knowledge"
                              ? "General model response"
                              : msg.response.grounding_type === "document_grounded"
                              ? "Knowledge-base grounded"
                              : msg.response.grounding_type === "demonstration"
                              ? "Demonstration data"
                              : msg.response.grounding_type === "recorded_replay"
                              ? "Recorded replay"
                              : "Ungrounded"}
                          </span>
                        )}
                        {isStreamingThis && (
                          <span
                            className="text-[11px]"
                            style={{ color: "var(--accent)" }}
                          >
                            thinking...
                          </span>
                        )}
                      </div>

                      {/* Kinetic Fluid-Ink Prose & Neon Caret */}
                      <StreamingMessage
                        id={msg.id}
                        content={msg.content}
                        isStreaming={isStreamingThis}
                        colorTheme={colorTheme}
                        highlightedCitation={
                          latestAssistantMsg?.id === msg.id ? highlightedCitation : null
                        }
                        onSelectCitation={(num) => handleSelectCitation(msg.id, num)}
                      />

                      {/* Deferred Footer Bar */}
                      {!isStreamingThis && msg.content && (
                        <motion.div
                          initial={{ opacity: 0, y: 4 }}
                          animate={{ opacity: 1, y: 0 }}
                          transition={{ duration: 0.25, delay: 0.1 }}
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
                        </motion.div>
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

        {/* Floating Frosted Search Input Bar */}
        <div className="pointer-events-none absolute inset-x-0 bottom-0 px-6 pb-5 pt-4">
          <div className="pointer-events-auto relative mx-auto max-w-3xl">
            <div
              className={`rounded-2xl p-2.5 flex flex-col gap-2 transition-all duration-300 ${
                colorTheme === "light"
                  ? "bg-white/85 backdrop-blur-xl border border-neutral-200/80 shadow-2xl shadow-neutral-900/5 focus-within:border-emerald-500/50 focus-within:ring-2 focus-within:ring-emerald-500/10"
                  : "border border-white/10 bg-neutral-900/70 backdrop-blur-xl shadow-xl shadow-black/40 focus-within:border-emerald-500/50 focus-within:shadow-[0_0_20px_rgba(16,185,129,0.18)]"
              }`}
            >
              {/* Top Custom Glass Controls Row */}
              <div className="flex flex-wrap items-center justify-between gap-2 px-1">
                <div className="flex flex-wrap items-center gap-2">
                  <GlassSelectPill
                    label="Retrieval"
                    value={retrievalMode}
                    isLight={colorTheme === "light"}
                    options={[
                      { value: "hybrid", label: "Hybrid (Dense + BM25)" },
                      { value: "dense", label: "Dense" },
                      { value: "sparse", label: "Sparse BM25" },
                    ]}
                    onChange={setRetrievalMode}
                  />
                  <GlassSelectPill
                    label="Strategy"
                    value={strategy}
                    isLight={colorTheme === "light"}
                    options={[
                      { value: "adaptive", label: "Adaptive" },
                      { value: "baseline", label: "Baseline" },
                    ]}
                    onChange={setStrategy}
                  />
                  <GlassSelectPill
                    label="Mode"
                    value={chatMode}
                    isLight={colorTheme === "light"}
                    options={[
                      { value: "auto", label: "Auto" },
                      { value: "knowledge_base", label: "Knowledge Base" },
                      { value: "general_chat", label: "General Chat" },
                    ]}
                    onChange={setChatMode}
                  />
                  <button
                    type="button"
                    role="switch"
                    aria-checked={reflect}
                    onClick={() => setReflect((v) => !v)}
                    className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs transition-all ${
                      colorTheme === "light"
                        ? reflect
                          ? "border border-emerald-500/40 bg-emerald-50 text-emerald-700 font-medium"
                          : "border border-neutral-200 bg-neutral-100 text-neutral-600 hover:bg-neutral-200/80 hover:text-neutral-800"
                        : reflect
                        ? "border border-emerald-500/40 bg-emerald-500/15 text-emerald-300 shadow-[0_0_10px_rgba(16,185,129,0.2)]"
                        : "border border-white/10 text-neutral-400 bg-neutral-900/40 hover:text-neutral-200"
                    }`}
                  >
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        reflect
                          ? "bg-emerald-500"
                          : colorTheme === "light"
                          ? "bg-neutral-400"
                          : "bg-neutral-500"
                      }`}
                    />
                    <span>Self-reflection</span>
                  </button>
                </div>
              </div>

              {/* Inner Borderless Textarea + Circular Send Button */}
              <div className="flex items-end gap-3 px-1.5 pb-0.5">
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
                  className={`composer-input min-h-[28px] max-h-36 w-full resize-none bg-transparent border-0 outline-none focus:outline-none focus:ring-0 focus-visible:outline-none ring-0 text-sm leading-relaxed ${
                    colorTheme === "light"
                      ? "text-neutral-800 placeholder-neutral-400"
                      : "text-neutral-100 placeholder:text-neutral-400"
                  }`}
                />

                {streaming ? (
                  <motion.button
                    type="button"
                    whileTap={{ scale: 0.95 }}
                    onClick={handleStop}
                    className={`inline-flex h-8 shrink-0 items-center gap-1.5 rounded-full border px-3 text-xs font-medium transition-all ${
                      colorTheme === "light"
                        ? "border-neutral-200 bg-neutral-100 text-neutral-700 hover:bg-neutral-200"
                        : "border-white/10 bg-neutral-800/80 text-neutral-200 hover:bg-neutral-700/80"
                    }`}
                  >
                    <Square className="h-3 w-3" />
                    Stop
                  </motion.button>
                ) : (
                  <button
                    type="button"
                    aria-label="Run"
                    onClick={() => void executeRun()}
                    disabled={!question.trim()}
                    className={`w-8 h-8 shrink-0 rounded-full flex items-center justify-center transition-all ${
                      question.trim()
                        ? colorTheme === "light"
                          ? "bg-emerald-600 hover:bg-emerald-700 text-white shadow-sm hover:scale-105 active:scale-95"
                          : "bg-emerald-500 text-black hover:bg-emerald-400 hover:scale-105 active:scale-95 shadow-[0_0_12px_rgba(16,185,129,0.4)]"
                        : colorTheme === "light"
                        ? "bg-neutral-200 text-neutral-400 cursor-not-allowed"
                        : "bg-neutral-800/60 text-neutral-500 cursor-not-allowed"
                    }`}
                  >
                    <ArrowUp className="h-4 w-4" />
                  </button>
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
