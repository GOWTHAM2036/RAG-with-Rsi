import { useEffect, useMemo, useState } from "react";
import { Command, Search, X } from "lucide-react";
import type { NavTabId } from "../../types";

export interface PaletteCommand {
  id: string;
  label: string;
  group: string;
  hint?: string;
  run: () => void;
}

export function CommandPalette({
  open,
  onClose,
  onNavigate,
  onToggleReducedMotion,
  onToggleLowPerf,
}: {
  open: boolean;
  onClose: () => void;
  onNavigate: (tab: NavTabId) => void;
  onToggleReducedMotion: () => void;
  onToggleLowPerf: () => void;
}) {
  const [query, setQuery] = useState("");

  useEffect(() => {
    if (!open) setQuery("");
  }, [open]);

  const commands = useMemo<PaletteCommand[]>(
    () => [
      { id: "nav-command", label: "Go to Command Center", group: "Views", hint: "Workspace", run: () => onNavigate("command") },
      { id: "nav-explorer", label: "Go to Knowledge Explorer", group: "Views", hint: "Graph", run: () => onNavigate("explorer") },
      { id: "nav-pipeline", label: "Go to Pipeline Explorer", group: "Views", hint: "Workflow", run: () => onNavigate("pipeline") },
      { id: "nav-rsi", label: "Go to RSI Evolution", group: "Views", hint: "Observability", run: () => onNavigate("rsi") },
      { id: "nav-playground", label: "Go to RAG Playground", group: "Tools", hint: "Chat", run: () => onNavigate("playground") },
      { id: "nav-documents", label: "Go to Document Management", group: "Tools", hint: "Corpus", run: () => onNavigate("documents") },
      { id: "nav-retrieval", label: "Go to Retrieval Lab", group: "Tools", hint: "Rankings", run: () => onNavigate("retrieval") },
      { id: "act-motion", label: "Toggle Reduced Motion", group: "Appearance", run: onToggleReducedMotion },
      { id: "act-perf", label: "Toggle Low-Performance Mode", group: "Appearance", run: onToggleLowPerf },
    ],
    [onNavigate, onToggleLowPerf, onToggleReducedMotion]
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands;
    return commands.filter(
      (c) => c.label.toLowerCase().includes(q) || c.group.toLowerCase().includes(q)
    );
  }, [commands, query]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/35 px-4 pt-20"
      role="dialog"
      aria-modal="true"
      aria-label="Global Command Palette"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg overflow-hidden rounded-[8px] border"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border-strong)",
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="flex items-center gap-2 border-b px-3 py-2"
          style={{ borderColor: "var(--border)" }}
        >
          <Search className="h-3.5 w-3.5" style={{ color: "var(--text-secondary)" }} />
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to view or toggle mode..."
            className="w-full bg-transparent text-[13px] outline-none"
            style={{ color: "var(--text-primary)" }}
          />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close command palette"
            className="rounded p-1"
            style={{ color: "var(--text-secondary)" }}
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
        <div className="max-h-72 overflow-y-auto p-1.5">
          {filtered.map((cmd) => (
            <button
              key={cmd.id}
              type="button"
              onClick={() => {
                cmd.run();
                onClose();
              }}
              className="flex w-full items-center justify-between rounded-[6px] px-2.5 py-1.5 text-left text-[13px] transition-colors hover:bg-[var(--surface-secondary)]"
              style={{ color: "var(--text-primary)" }}
            >
              <div className="flex items-center gap-2">
                <Command className="h-3.5 w-3.5" style={{ color: "var(--text-secondary)" }} />
                <span>{cmd.label}</span>
              </div>
              <span className="text-[11px]" style={{ color: "var(--text-secondary)" }}>
                {cmd.hint ?? cmd.group}
              </span>
            </button>
          ))}
          {filtered.length === 0 && (
            <div className="px-3 py-5 text-center text-[12px]" style={{ color: "var(--text-secondary)" }}>
              No matching commands.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
