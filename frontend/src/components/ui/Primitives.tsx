import type { ReactNode } from "react";

export function EvoRagLogo({ compact = false }: { compact?: boolean }) {
  return (
    <div className="flex items-center gap-2 select-none">
      <div
        className="flex h-7 w-7 shrink-0 items-center justify-center rounded-[6px] border"
        style={{
          backgroundColor: "var(--surface)",
          borderColor: "var(--border)",
        }}
      >
        <svg viewBox="0 0 24 24" className="h-4 w-4" aria-hidden="true">
          <line x1="12" y1="5" x2="6" y2="18" stroke="var(--accent)" strokeWidth="1.5" />
          <line x1="12" y1="5" x2="18" y2="18" stroke="var(--accent)" strokeWidth="1.5" />
          <line x1="6" y1="18" x2="18" y2="18" stroke="var(--border-strong)" strokeWidth="1.5" />
          <circle cx="12" cy="5" r="2.2" fill="var(--primary)" />
          <circle cx="6" cy="18" r="2" fill="var(--accent)" />
          <circle cx="18" cy="18" r="2" fill="var(--accent)" />
        </svg>
      </div>
      {!compact && (
        <div className="min-w-0 leading-none">
          <span
            className="text-[14px] font-semibold tracking-tight"
            style={{ color: "var(--text-primary)" }}
          >
            EvoRAG
          </span>
        </div>
      )}
    </div>
  );
}

export type StatusKind = "error" | "running";

export function StatusBadge({ kind, label }: { kind: StatusKind; label?: string }) {
  const isError = kind === "error";
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-[6px] border px-2 py-0.5 text-[11px] font-medium"
      style={{
        backgroundColor: isError ? "var(--error-soft)" : "var(--surface-secondary)",
        color: isError ? "var(--error)" : "var(--primary)",
        borderColor: "var(--border)",
      }}
    >
      <span
        className="h-1.5 w-1.5 rounded-full"
        style={{
          backgroundColor: isError ? "var(--error)" : "var(--primary)",
        }}
      />
      {label ?? (isError ? "Error" : "Running")}
    </span>
  );
}

export type ProvenanceKind = "LIVE" | "DEMO" | "UNAVAILABLE" | "BLOCKED" | "STATIC" | "PLANNED";

export function ProvenanceBadge({
  label,
  kind,
}: {
  kind: ProvenanceKind;
  label?: string;
}) {
  return (
    <span
      className="inline-flex items-center rounded-[6px] border px-1.5 py-0.5 text-[11px] font-normal"
      style={{
        backgroundColor: "var(--surface-secondary)",
        color: "var(--text-secondary)",
        borderColor: "var(--border)",
      }}
    >
      {label ?? kind.toLowerCase()}
    </span>
  );
}

export function SurfaceCard({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
  accent?: "none" | "cyan" | "purple";
}) {
  return (
    <section
      className={`rounded-[8px] border ${className}`}
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
      }}
    >
      {children}
    </section>
  );
}

export function SkeletonBlock({ className = "h-12 w-full" }: { className?: string }) {
  return (
    <div
      className={`animate-pulse rounded-[6px] ${className}`}
      style={{ backgroundColor: "var(--surface-secondary)" }}
    />
  );
}
