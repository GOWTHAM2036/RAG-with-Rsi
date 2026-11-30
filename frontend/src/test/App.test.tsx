import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { ApiError, consumeNdjsonStream } from "../api";
import { isSupportedDocumentFile } from "../components/DocumentManagement";
import { DEMO_PROVENANCE_GRAPH } from "../data/demoCorpus";
import { isSafeHttpUrl, parseMarkdownBlocks } from "../utils/markdown";

describe("EvoRAG Phase 11.3 Functional AI Workspace", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("Offline in unit test"));
  });

  it("automatically replays recorded runs offline with simplified sidebar, theme toggle, and system popover", async () => {
    const user = userEvent.setup();
    render(<App />);

    expect(screen.getAllByText(/Recorded demo/i).length).toBeGreaterThan(0);

    // Unified sidebar has the 4 core views and no double sidebar
    const nav = screen.getByRole("complementary", { name: /Primary Sidebar Navigation/i });
    expect(nav).toHaveTextContent("Chat");
    expect(nav).toHaveTextContent("Knowledge Explorer");
    expect(nav).toHaveTextContent("Pipeline Explorer");
    expect(nav).toHaveTextContent("RSI Evolution");
    expect(nav).toHaveTextContent("New chat");
    expect(nav).not.toHaveTextContent("RAG Playground");
    expect(nav).not.toHaveTextContent("Evaluation Arena");

    // Top-bar System popover
    await user.click(screen.getByRole("button", { name: /System status/i }));
    expect(screen.getAllByText(/3 GiB RAM/i).length).toBeGreaterThan(0);

    // Light/dark theme toggle persists to localStorage (defaults to light)
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
    await user.click(screen.getByRole("button", { name: /Switch to dark theme/i }));
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(window.localStorage.getItem("evorag-color-theme")).toBe("dark");

    // Clickable citation chip opens collapsible inspector and expands the source snippet
    const chip = screen.getAllByRole("button", { name: "[1]" })[0];
    await user.click(chip);
    expect(screen.getByText("doc-arch:c0")).toBeInTheDocument();

    // Clear resets thread and reveals calm empty state + starter prompts
    await user.click(screen.getByRole("button", { name: /Clear/i }));
    expect(
      screen.getByText(/What would you like to research\?/i)
    ).toBeInTheDocument();

    // Click an example suggestion to replay a recorded run
    await user.click(
      screen.getAllByRole("button", {
        name: /How does the 3 GiB RAM admission floor prevent local OOM\?/i,
      })[0]
    );
    expect(
      (await screen.findAllByText(/804 ms/i, {}, { timeout: 4000 })).length
    ).toBeGreaterThan(0);

    // Custom typed query runs in multi-turn stream once previous replay finishes
    const runBtn = await screen.findByRole("button", { name: /^Run$/i }, { timeout: 5000 });
    const queryInput = screen.getByLabelText(/Ask a grounded question/i) as HTMLTextAreaElement;
    await user.clear(queryInput);
    await user.type(queryInput, "Explain weighted RRF fusion");
    await user.click(runBtn);
    expect(
      (await screen.findAllByText(/1073 ms/i, {}, { timeout: 4000 })).length
    ).toBeGreaterThan(0);
  });

  it("renders Pipeline Explorer recorded latencies and RSI Evolution v0 vs v3 with Cycles/Lineage/Promotion tabs", async () => {
    const user = userEvent.setup();
    render(<App />);

    // Pipeline Explorer defaults to Recorded execution and maps Dense/BM25 -> 9.4ms
    await user.click(screen.getByRole("button", { name: /Pipeline Explorer/i }));
    expect(
      await screen.findByRole("heading", { name: /Pipeline Explorer/i })
    ).toBeInTheDocument();
    expect(screen.getAllByText(/9\.4\s*ms/i).length).toBeGreaterThan(0);

    // RSI Evolution renders Baseline vs Evolved and Experiments/Lineage/Promotion tabs
    await user.click(screen.getByRole("button", { name: /RSI Evolution/i }));
    expect(
      await screen.findByRole("heading", { name: /RSI Evolution/i })
    ).toBeInTheDocument();
    expect(screen.getByText(/Side-by-Side Output Diff/i)).toBeInTheDocument();
    expect(screen.getByText(/RSI Cycle History \(0–5\)/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Config Lineage/i }));
    expect(await screen.findByText(/Quality Δ/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Promotion & Governance/i }));
    expect(
      await screen.findByText(/Owner-CLI Governance & Promotion Gate/i)
    ).toBeInTheDocument();
  });

  it("renders Knowledge Explorer inspector and Table View", async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole("button", { name: /Knowledge Explorer/i }));
    expect(
      await screen.findByRole("heading", { name: /Provenance explorer/i })
    ).toBeInTheDocument();
    expect(screen.getByText(/Node inspector/i)).toBeInTheDocument();
    expect(screen.getAllByText(/architecture\.md/i).length).toBeGreaterThan(0);

    // Table columns are hidden before toggling Table View
    expect(screen.queryByRole("columnheader", { name: "Connections" })).not.toBeInTheDocument();

    // Toggle Table View to reveal the accessible node table
    await user.click(screen.getByRole("button", { name: /Table View/i }));
    expect(screen.getByRole("columnheader", { name: "Connections" })).toBeInTheDocument();
    expect(screen.getAllByText(/architecture\.md/i).length).toBeGreaterThan(0);

    // Search filters nodes in the table and clearing restores them
    const filterInput = screen.getByPlaceholderText(/Filter by label or id/i);
    await user.type(filterInput, "nonexistent-node-xyz");
    expect(screen.queryAllByRole("row")).toHaveLength(1);
    await user.clear(filterInput);
    expect(screen.queryAllByRole("row").length).toBeGreaterThan(1);
  });

  it("supports RAG Playground conversations, demo query execution, and cross-view citation navigation", async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.keyboard("{Control>}k{/Control}");
    await user.click(await screen.findByRole("button", { name: /Go to RAG Playground/i }));

    expect(await screen.findByText(/Grounded conversational workbench/i)).toBeInTheDocument();

    // Create a new conversation and submit a query
    await user.click(screen.getByRole("button", { name: /New Conversation/i }));
    const input = screen.getByLabelText(/Playground question input/i);
    await user.type(input, "Explain context budget");
    await user.click(screen.getByRole("button", { name: /Send/i }));

    expect(await screen.findByText(/\[DEMO RESPONSE\]/i)).toBeInTheDocument();

    // Cross-view citation navigation to Document Management
    await user.click(screen.getByRole("button", { name: /Open Document/i }));
    expect(
      await screen.findByText(/DOCUMENT MANAGEMENT & PROVENANCE INSPECTOR/i)
    ).toBeInTheDocument();
  });

  it("validates Document Management file formats and supports revision/chunk inspection", async () => {
    const user = userEvent.setup();
    render(<App />);

    expect(isSupportedDocumentFile("notes.md")).toBe(true);
    expect(isSupportedDocumentFile("data.csv")).toBe(true);
    expect(isSupportedDocumentFile("spec.json")).toBe(true);
    expect(isSupportedDocumentFile("readme.txt")).toBe(true);
    expect(isSupportedDocumentFile("report.pdf")).toBe(false);
    expect(isSupportedDocumentFile("paper.docx")).toBe(false);

    await user.keyboard("{Control>}k{/Control}");
    await user.click(await screen.findByRole("button", { name: /Go to Document Management/i }));

    expect(
      await screen.findByText(/DOCUMENT MANAGEMENT & PROVENANCE INSPECTOR/i)
    ).toBeInTheDocument();
    expect(screen.getByLabelText(/Document revision selector/i)).toBeInTheDocument();
    expect(screen.getAllByText(/architecture\.md/i).length).toBeGreaterThan(0);
  });

  it("renders Retrieval Lab rankings, educational simulator, and cross-view links", async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.keyboard("{Control>}k{/Control}");
    await user.click(await screen.findByRole("button", { name: /Go to Retrieval Lab/i }));

    expect(
      await screen.findByText(/RETRIEVAL LAB · SCIENTIFIC RANKING COMPARISON/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/EDUCATIONAL SIMULATION · DOES NOT AFFECT LIVE CONFIG/i)
    ).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText(/Retrieval Lab mode/i), "sparse");
    await user.click(screen.getByRole("button", { name: /Compare Rankings/i }));
    expect(screen.getByText(/effective_mode:/i)).toBeInTheDocument();

    await user.click(screen.getAllByRole("button", { name: /Graph Node/i })[0]);
    expect(await screen.findByText(/Provenance Explorer/i)).toBeInTheDocument();
  });

  it("parses NDJSON streams with partial frames, UTF-8 boundaries, and malformed lines safely", async () => {
    const encoder = new TextEncoder();
    const chunks = [
      encoder.encode('{"event":"retrieving"}\n{"ev'),
      encoder.encode('ent":"generating"}\nnot-json-frame\n{"event":"completed","trace_id":"t-1"}\n'),
    ];
    let idx = 0;
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (idx < chunks.length) {
          controller.enqueue(chunks[idx++]);
        } else {
          controller.close();
        }
      },
    });

    const events: string[] = [];
    const malformed: string[] = [];
    await consumeNdjsonStream(
      stream,
      (ev) => events.push(ev.event),
      (raw) => malformed.push(raw)
    );

    expect(events).toEqual(["retrieving", "generating", "completed"]);
    expect(malformed).toEqual(["not-json-frame"]);
  });

  it("handles HTTP 503 resource admission rejections and Markdown XSS sanitization", async () => {
    const err = new ApiError(503, "insufficient_memory: 3 GiB floor required");
    expect(err.isResourceRejection).toBe(true);

    expect(isSafeHttpUrl("https://example.com")).toBe(true);
    expect(isSafeHttpUrl("javascript:alert(1)")).toBe(false);

    const blocks = parseMarkdownBlocks("# Title\n\n```python\nx = 1\n```\n\n- item");
    expect(blocks.map((b) => b.kind)).toEqual(["heading", "code", "list"]);

    const user = userEvent.setup();
    render(<App />);
    await user.keyboard("{Control>}k{/Control}");
    await waitFor(() => {
      expect(screen.getByRole("dialog", { name: /Global Command Palette/i })).toBeInTheDocument();
    });
    expect(DEMO_PROVENANCE_GRAPH.nodes.length).toBeGreaterThanOrEqual(200);
  });

  it("handles greetings and unsupported questions without returning hardcoded SQLite WAL demo answers", async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole("button", { name: /New chat/i }));
    const input = screen.getByLabelText(/Ask a grounded question/i);
    await user.type(input, "Hi");
    await user.click(screen.getByRole("button", { name: /^Run$/i }));

    expect(await screen.findByText(/Hello! How can I help you today\?/i)).toBeInTheDocument();
    expect(screen.queryByText(/PRAGMA journal_mode=WAL/i)).not.toBeInTheDocument();

    await user.type(input, "What is the weather on Mars?");
    await user.click(screen.getByRole("button", { name: /^Run$/i }));

    expect(
      await screen.findByText(/Demo mode cannot answer/i)
    ).toBeInTheDocument();
    expect(screen.queryByText(/PRAGMA journal_mode=WAL/i)).not.toBeInTheDocument();

    await user.type(input, "What are documents available");
    await user.click(screen.getByRole("button", { name: /^Run$/i }));
    expect(
      await screen.findByText(/\[Demo Mode\] Synthetic demonstration documents/i)
    ).toBeInTheDocument();
    expect(screen.queryByText(/available_ram_bytes/i)).not.toBeInTheDocument();
  });
});
