import { DEMO_DOCUMENTS, DEMO_PROVENANCE_GRAPH } from "./data/demoCorpus";
import rawDemoDataset from "./demo/runs.json";
import type {
  ConfigurationVersion,
  DemoDataset,
  DemoRecordedRun,
  DocumentInfo,
  EmbeddingJob,
  IngestResult,
  ModelAvailability,
  PromotionRecommendation,
  ProvenanceGraphResponse,
  RAGExecutionTrace,
  RAGRequest,
  RAGResponse,
  RAGStreamEvent,
  RetrieveRequest,
  RetrieveResponse,
  SparseIndexJob,
  SparseIndexStatus,
  StoredChunk,
  VersionInfo,
} from "./types";

export const DEMO_DATASET = rawDemoDataset as DemoDataset;

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly isResourceRejection: boolean;

  constructor(status: number, detail: string) {
    super(detail || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.isResourceRejection = status === 503;
  }
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const text = await res.text();
    if (!text) return `HTTP ${res.status}`;
    const parsed = JSON.parse(text) as Record<string, unknown>;
    if (typeof parsed.detail === "string") return parsed.detail;
    if (typeof parsed.error === "string") return parsed.error;
    return text.slice(0, 240);
  } catch {
    return `HTTP ${res.status}`;
  }
}

async function requestJson<T>(
  url: string,
  init?: RequestInit,
  timeoutMs = 5000
): Promise<T> {
  const controller = new AbortController();
  const externalSignal = init?.signal;
  if (externalSignal) {
    if (externalSignal.aborted) controller.abort();
    else externalSignal.addEventListener("abort", () => controller.abort(), { once: true });
  }
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...init, signal: controller.signal });
    if (!res.ok) {
      throw new ApiError(res.status, await parseErrorDetail(res));
    }
    return (await res.json()) as T;
  } finally {
    window.clearTimeout(timer);
  }
}

export async function consumeNdjsonStream(
  body: ReadableStream<Uint8Array>,
  onEvent: (ev: RAGStreamEvent) => void,
  onMalformedLine?: (rawLine: string) => void
): Promise<void> {
  const reader = body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: false });
  let buffer = "";

  const processLine = (line: string) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    try {
      const parsed = JSON.parse(trimmed) as RAGStreamEvent;
      if (parsed && typeof parsed.event === "string") {
        onEvent(parsed);
      } else {
        onMalformedLine?.(trimmed);
      }
    } catch {
      onMalformedLine?.(trimmed);
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        processLine(line);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      processLine(buffer);
    }
  } finally {
    reader.releaseLock();
  }
}

export const api = {
  health: (signal?: AbortSignal) =>
    requestJson<{ status: string }>("/health", { signal }, 1500),
  ready: (signal?: AbortSignal) =>
    requestJson<Record<string, unknown>>("/ready?inference=true", { signal }, 2500),
  modelsStatus: (signal?: AbortSignal) =>
    requestJson<ModelAvailability>("/api/v1/models/status", { signal }, 2500),
  ragStatus: (signal?: AbortSignal) =>
    requestJson<Record<string, unknown>>("/api/v1/rag/status", { signal }),
  reflectionStatus: (signal?: AbortSignal) =>
    requestJson<Record<string, unknown>>("/api/v1/rag/reflection/status", { signal }),
  rsiStatus: (signal?: AbortSignal) =>
    requestJson<Record<string, unknown>>("/api/v1/rsi/status", { signal }),
  rsiConfigurations: (signal?: AbortSignal) =>
    requestJson<ConfigurationVersion[]>("/api/v1/rsi/configurations", { signal }),
  rsiRecommendations: (signal?: AbortSignal) =>
    requestJson<PromotionRecommendation[]>("/api/v1/rsi/recommendations", { signal }),
  provenanceGraph: (maxNodes = 250, signal?: AbortSignal) =>
    requestJson<ProvenanceGraphResponse>(
      `/api/v1/graph/provenance?max_nodes=${maxNodes}`,
      { signal }
    ),

  // Documents & Ingestion
  listDocuments: (limit = 50, offset = 0, signal?: AbortSignal) =>
    requestJson<DocumentInfo[]>(
      `/api/v1/documents?limit=${limit}&offset=${offset}`,
      { signal }
    ),
  getDocument: (documentId: string, signal?: AbortSignal) =>
    requestJson<DocumentInfo>(
      `/api/v1/documents/${encodeURIComponent(documentId)}`,
      { signal }
    ),
  getDocumentVersions: (documentId: string, limit = 20, offset = 0, signal?: AbortSignal) =>
    requestJson<VersionInfo[]>(
      `/api/v1/documents/${encodeURIComponent(documentId)}/versions?limit=${limit}&offset=${offset}`,
      { signal }
    ),
  getDocumentChunks: (
    documentId: string,
    version?: number | null,
    limit = 50,
    offset = 0,
    signal?: AbortSignal
  ) => {
    const params = new URLSearchParams({
      limit: String(limit),
      offset: String(offset),
    });
    if (version != null) params.set("version", String(version));
    return requestJson<StoredChunk[]>(
      `/api/v1/documents/${encodeURIComponent(documentId)}/chunks?${params.toString()}`,
      { signal }
    );
  },
  uploadDocument: async (file: File, signal?: AbortSignal): Promise<IngestResult> => {
    const buffer = await file.arrayBuffer();
    return requestJson<IngestResult>(
      "/api/v1/documents",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Filename": file.name,
        },
        body: buffer,
        signal,
      },
      20000
    );
  },

  // Embeddings & Index
  embedDocument: (documentId: string, version?: number | null, signal?: AbortSignal) => {
    const q = version != null ? `?version=${version}` : "";
    return requestJson<EmbeddingJob>(
      `/api/v1/documents/${encodeURIComponent(documentId)}/embed${q}`,
      { method: "POST", signal },
      10000
    );
  },
  getEmbeddingJob: (jobId: string, signal?: AbortSignal) =>
    requestJson<EmbeddingJob>(
      `/api/v1/embedding-jobs/${encodeURIComponent(jobId)}`,
      { signal }
    ),
  cancelEmbeddingJob: (jobId: string, signal?: AbortSignal) =>
    requestJson<EmbeddingJob>(
      `/api/v1/embedding-jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: "POST", signal }
    ),
  indexStatus: (signal?: AbortSignal) =>
    requestJson<SparseIndexStatus>("/api/v1/index/status", { signal }),
  rebuildIndex: (signal?: AbortSignal) =>
    requestJson<SparseIndexJob>("/api/v1/index/rebuild", { method: "POST", signal }),

  // Retrieval & RAG
  retrieve: (payload: RetrieveRequest, signal?: AbortSignal) =>
    requestJson<RetrieveResponse>(
      "/api/v1/retrieve",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal,
      },
      15000
    ),
  ragPlan: (
    payload: { question: string; strategy: "baseline" | "adaptive" },
    signal?: AbortSignal
  ) =>
    requestJson<Record<string, unknown>>("/api/v1/rag/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    }),
  ragQuery: (payload: RAGRequest, signal?: AbortSignal) =>
    requestJson<RAGResponse>(
      "/api/v1/rag/query",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal,
      },
      45000
    ),
  getTrace: (traceId: string, signal?: AbortSignal) =>
    requestJson<RAGExecutionTrace>(
      `/api/v1/rag/traces/${encodeURIComponent(traceId)}`,
      { signal }
    ),

  async streamRagQuery(
    body: RAGRequest,
    onEvent: (ev: RAGStreamEvent) => void,
    signal?: AbortSignal,
    onMalformedLine?: (rawLine: string) => void
  ): Promise<void> {
    const controller = new AbortController();
    if (signal) {
      if (signal.aborted) controller.abort();
      else signal.addEventListener("abort", () => controller.abort(), { once: true });
    }
    const deadlineTimer = window.setTimeout(() => controller.abort(), 45000);
    try {
      const res = await fetch("/api/v1/rag/query/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...body,
          include_citations: body.include_citations ?? true,
          include_metrics: body.include_metrics ?? true,
          include_query_plan: body.include_query_plan ?? body.strategy === "adaptive",
          include_retrieval_diagnostics: body.include_retrieval_diagnostics ?? true,
          include_reflection_summary: body.include_reflection_summary ?? body.reflection_enabled,
        }),
        signal: controller.signal,
      });
      if (!res.ok || !res.body) {
        throw new ApiError(res.status, await parseErrorDetail(res));
      }
      await consumeNdjsonStream(res.body, onEvent, onMalformedLine);
    } finally {
      window.clearTimeout(deadlineTimer);
    }
  },
};

export function toRagResponse(run: DemoRecordedRun): RAGResponse {
  return {
    answer: run.answer,
    status: "answered",
    admission_outcome: "admitted",
    citations: run.citations.map((c) => ({
      citation_number: c.citation_number,
      evidence_id: `ev-${run.id}-${c.citation_number}`,
      document_id: c.document_id,
      version: 1,
      chunk_id: c.chunk_id,
      source_id: c.doc_name,
      excerpt: c.snippet,
    })),
    limitations: [],
    retrieval_mode: run.retrieval_mode,
    effective_retrieval_mode: run.retrieval_mode,
    degraded: false,
    degradation_reason: null,
    trace_id: run.trace_id,
    strategy_mode: run.strategy,
    metrics: {
      total_latency_ms: run.total_latency_ms,
      config_version: run.config_version,
      stage_latencies: run.stage_latencies,
    },
  };
}

export function classifyDemoConversationalIntent(
  question: string
): { intent: string; answer: string } | null {
  const cleaned = question.trim().toLowerCase().replace(/[!?.,:;]+$/g, "").trim();
  if (!cleaned) return null;
  if (
    /^(?:hi|hii|hello|hey|hiya|yo|sup|greetings|good morning|good afternoon|good evening|hi there|hello there|hey there|hi evorag|hello evorag|hey evorag)$/.test(
      cleaned
    )
  ) {
    return { intent: "GREETING", answer: "Hello! How can I help you today?" };
  }
  if (/^(?:bye|goodbye|good bye|see you|see ya|cya|take care|farewell|later)$/.test(cleaned)) {
    return {
      intent: "FAREWELL",
      answer: "Goodbye! Feel free to return whenever you have more questions.",
    };
  }
  if (
    /^(?:thanks|thank you|thank you very much|thanks a lot|many thanks|thx|ty|appreciate it)$/.test(
      cleaned
    )
  ) {
    return {
      intent: "GRATITUDE",
      answer: "You're welcome! Let me know if there is anything else I can help you with.",
    };
  }
  if (/^(?:who are you|what are you|tell me about yourself|introduce yourself)$/.test(cleaned)) {
    return {
      intent: "IDENTITY",
      answer:
        "I'm EvoRAG, an AI research assistant designed to retrieve, analyze, and verify information from your knowledge base.",
    };
  }
  if (
    /^(?:help|help me|what can you do|what do you do|how do i use (?:this|evorag)|what are your capabilities)$/.test(
      cleaned
    )
  ) {
    return {
      intent: "HELP",
      answer:
        "I can search your uploaded documents, synthesize grounded answers with verified citations, compare concepts across your knowledge base, summarize documents, and run adaptive retrieval or self-reflection checks.",
    };
  }
  return null;
}

export function createUnsupportedDemoResponse(
  question: string,
  retrievalMode: "hybrid" | "sparse" | "dense",
  strategy: "baseline" | "adaptive"
): RAGResponse {
  return {
    answer: `Demo mode cannot answer "${question}" because no live backend or LLM is connected, and arbitrary questions are never matched to unrelated prerecorded runs. Switch to Live mode (with FastAPI running) or click a recorded run in the sidebar to replay it.`,
    status: "insufficient_evidence",
    admission_outcome: "insufficient_evidence",
    citations: [],
    limitations: [
      "Demonstration mode only supports conversational greetings, demo document inventory, and explicit recorded-run replay.",
    ],
    retrieval_mode: retrievalMode,
    effective_retrieval_mode: retrievalMode,
    degraded: false,
    degradation_reason: null,
    trace_id: `demo-unsupported-${Date.now()}`,
    strategy_mode: strategy,
    response_route: "knowledge_rag",
    grounding_type: "demonstration",
  };
}

export function handleDemoCapabilityQuery(
  question: string,
  retrievalMode: "hybrid" | "sparse" | "dense",
  strategy: "baseline" | "adaptive"
): RAGResponse {
  const conv = classifyDemoConversationalIntent(question);
  if (conv) {
    return {
      answer: conv.answer,
      status: "answered",
      admission_outcome: "accepted",
      citations: [],
      limitations: [],
      retrieval_mode: retrievalMode,
      effective_retrieval_mode: retrievalMode,
      degraded: false,
      degradation_reason: null,
      trace_id: `conv-${Date.now()}`,
      strategy_mode: strategy,
      response_route: "direct_conversational",
      detected_intent: conv.intent,
      grounding_type: "conversational",
    };
  }

  const lower = question.trim().toLowerCase();
  if (
    /\b(?:what\s+(?:are\s+)?(?:the\s+)?documents|which\s+documents|list\s+(?:my\s+|all\s+|the\s+)?documents|document\s+inventory|how\s+many\s+(?:documents|chunks))\b/.test(
      lower
    )
  ) {
    const lines = [
      `[Demo Mode] Synthetic demonstration documents (${DEMO_DOCUMENTS.length}):`,
      ...DEMO_DOCUMENTS.map(
        (d) => `- ${d.source} (\`${d.document_id}\`, rev v${d.latest_version})`
      ),
      "Connect the live FastAPI backend and switch to Live mode to inspect your real uploaded repository.",
    ];
    return {
      answer: lines.join("\n"),
      status: "answered",
      admission_outcome: "accepted",
      citations: [],
      limitations: ["Synthetic demonstration inventory; live backend not queried."],
      retrieval_mode: retrievalMode,
      effective_retrieval_mode: retrievalMode,
      degraded: false,
      degradation_reason: null,
      trace_id: `demo-inv-${Date.now()}`,
      strategy_mode: strategy,
      response_route: "system_capability",
      detected_intent: "DOCUMENT_INVENTORY",
      grounding_type: "demonstration",
    };
  }

  if (
    /\b(?:which\s+models|what\s+models|how\s+much\s+(?:ram|memory|vram)|rsi\s+(?:config|configuration|status)|current\s+configuration)\b/.test(
      lower
    )
  ) {
    return {
      answer:
        "[Demo Mode] Live system resources, installed Ollama models, and active RSI state require a connected FastAPI backend in Live mode.",
      status: "insufficient_evidence",
      admission_outcome: "insufficient_evidence",
      citations: [],
      limitations: ["Demonstration mode does not fabricate live hardware or model inventory."],
      retrieval_mode: retrievalMode,
      effective_retrieval_mode: retrievalMode,
      degraded: false,
      degradation_reason: null,
      trace_id: `demo-sys-${Date.now()}`,
      strategy_mode: strategy,
      response_route: "system_capability",
      grounding_type: "demonstration",
    };
  }

  return createUnsupportedDemoResponse(question, retrievalMode, strategy);
}

export function isDemoTopicSupported(question: string): boolean {
  const lower = question.toLowerCase();
  return [
    "sqlite",
    "wal",
    "ram",
    "3 gib",
    "admission",
    "qwen",
    "rrf",
    "bm25",
    "retrieval",
    "dense",
    "sparse",
    "hybrid",
    "context",
    "budget",
    "citation",
    "chunk",
    "evorag",
  ].some((kw) => lower.includes(kw));
}

const DEMO_STOPWORDS = new Set([
  "what",
  "the",
  "and",
  "for",
  "how",
  "why",
  "are",
  "does",
  "with",
  "from",
  "this",
  "that",
  "who",
  "when",
  "where",
  "which",
  "can",
  "you",
  "your",
  "about",
]);

export function findMatchingDemoRun(question: string): DemoRecordedRun | null {
  const normalized = question.trim().toLowerCase();
  if (!normalized) return null;
  const exact = DEMO_DATASET.runs.find((r) => r.query.toLowerCase() === normalized);
  if (exact) return exact;

  const tokens = normalized
    .replace(/[?.,!:;]+/g, " ")
    .split(/\s+/)
    .filter((t) => t.length > 2 && !DEMO_STOPWORDS.has(t));
  if (tokens.length === 0) return null;

  let best: DemoRecordedRun | null = null;
  let bestScore = 0;
  for (const run of DEMO_DATASET.runs) {
    const haystack = `${run.query} ${run.answer}`.toLowerCase();
    const score = tokens.reduce((acc, tok) => (haystack.includes(tok) ? acc + 1 : acc), 0);
    if (score > bestScore) {
      bestScore = score;
      best = run;
    }
  }
  return best;
}

function waitMs(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = window.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export async function streamDemoRun(
  run: DemoRecordedRun,
  onEvent: (ev: RAGStreamEvent) => void,
  signal?: AbortSignal,
  onAnswerToken?: (partialAnswer: string) => void
): Promise<void> {
  const stages: Array<{ event: string; detail: string; delay: number }> = [
    { event: "query", detail: "Validated query & budget", delay: 60 },
    { event: "analysis", detail: `Strategy: ${run.strategy}`, delay: 70 },
    { event: "embedding", detail: "qwen3-embedding:0.6b", delay: 80 },
    { event: "dense_bm25", detail: `${run.retrieved_chunks.length} candidates`, delay: 90 },
    { event: "rrf_fusion", detail: "rrf_k=60", delay: 60 },
    { event: "context", detail: "Packed 4096-token window", delay: 60 },
    { event: "generating", detail: run.config_version, delay: 80 },
  ];

  for (const st of stages) {
    await waitMs(st.delay, signal);
    onEvent({ event: st.event, trace_id: run.trace_id, detail: st.detail });
  }

  // Simulate smooth word-chunk streaming for the recorded answer
  if (onAnswerToken) {
    const words = run.answer.split(" ");
    const step = Math.max(2, Math.ceil(words.length / 14));
    for (let i = step; i <= words.length; i += step) {
      await waitMs(35, signal);
      onAnswerToken(words.slice(0, i).join(" "));
    }
    onAnswerToken(run.answer);
  }

  if (run.reflection_enabled) {
    await waitMs(70, signal);
    onEvent({ event: "reflection", trace_id: run.trace_id, detail: "1-cycle check" });
  }

  await waitMs(55, signal);
  onEvent({ event: "verifying", trace_id: run.trace_id, detail: `${run.citations.length} citations` });

  await waitMs(45, signal);
  onEvent({
    event: "completed",
    trace_id: run.trace_id,
    detail: `${run.total_latency_ms} ms`,
    response: {
      ...toRagResponse(run),
      grounding_type: "recorded_replay",
    },
  });
}

export { DEMO_PROVENANCE_GRAPH };
