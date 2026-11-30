import { Bell, Eye, Sliders, X } from "lucide-react";
import type {
  AppearanceSettings,
  InspectorPayload,
  NotificationItem,
} from "../../types";
import { ProvenanceBadge } from "../ui/Primitives";

export function ShellDrawer({
  activeDrawer,
  onClose,
  notifications,
  inspector,
  appearance,
  onUpdateAppearance,
}: {
  activeDrawer: "notifications" | "inspector" | "appearance" | null;
  onClose: () => void;
  notifications: NotificationItem[];
  inspector: InspectorPayload | null;
  appearance: AppearanceSettings;
  onUpdateAppearance: (patch: Partial<AppearanceSettings>) => void;
}) {
  if (!activeDrawer) return null;

  return (
    <aside
      aria-label={`${activeDrawer} panel`}
      className="fixed inset-y-0 right-0 z-40 flex w-full max-w-sm flex-col border-l"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
      }}
    >
      <div
        className="flex h-12 items-center justify-between border-b px-4"
        style={{ borderColor: "var(--border)" }}
      >
        <div
          className="flex items-center gap-2 text-[13px] font-medium"
          style={{ color: "var(--text-primary)" }}
        >
          {activeDrawer === "notifications" && (
            <Bell className="h-3.5 w-3.5" style={{ color: "var(--text-secondary)" }} />
          )}
          {activeDrawer === "inspector" && (
            <Eye className="h-3.5 w-3.5" style={{ color: "var(--text-secondary)" }} />
          )}
          {activeDrawer === "appearance" && (
            <Sliders className="h-3.5 w-3.5" style={{ color: "var(--text-secondary)" }} />
          )}
          {activeDrawer === "notifications"
            ? "Notifications"
            : activeDrawer === "inspector"
              ? "Inspector"
              : "Appearance"}
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close drawer"
          className="rounded p-1 hover:bg-[var(--surface-secondary)]"
          style={{ color: "var(--text-secondary)" }}
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      <div className="flex-1 space-y-2.5 overflow-y-auto p-4 text-[13px]">
        {activeDrawer === "notifications" &&
          notifications.map((n) => (
            <div
              key={n.id}
              className="space-y-1 rounded-[6px] border p-3"
              style={{
                backgroundColor: "var(--background)",
                borderColor: "var(--border)",
              }}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium" style={{ color: "var(--text-primary)" }}>
                  {n.title}
                </span>
                <ProvenanceBadge
                  kind={n.source === "live" ? "LIVE" : n.source === "demo" ? "DEMO" : "STATIC"}
                />
              </div>
              <p className="text-[12px]" style={{ color: "var(--text-secondary)" }}>
                {n.detail}
              </p>
              <div className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                {n.timestamp}
              </div>
            </div>
          ))}

        {activeDrawer === "inspector" &&
          (inspector ? (
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium" style={{ color: "var(--text-primary)" }}>
                  {inspector.title}
                </span>
                <ProvenanceBadge
                  kind={
                    inspector.provenance === "live"
                      ? "LIVE"
                      : inspector.provenance === "demo"
                        ? "DEMO"
                        : "STATIC"
                  }
                />
              </div>
              <p className="text-[12px]" style={{ color: "var(--text-secondary)" }}>
                {inspector.summary}
              </p>
              <div
                className="space-y-1.5 rounded-[6px] border p-3 font-mono text-[11px]"
                style={{
                  backgroundColor: "var(--background)",
                  borderColor: "var(--border)",
                }}
              >
                {Object.entries(inspector.fields).map(([k, v]) => (
                  <div key={k} className="flex items-center justify-between gap-3">
                    <span style={{ color: "var(--text-secondary)" }}>{k}</span>
                    <span className="truncate" style={{ color: "var(--text-primary)" }}>
                      {String(v ?? "null")}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div
              className="rounded-[6px] border p-4 text-[12px]"
              style={{
                backgroundColor: "var(--background)",
                borderColor: "var(--border)",
                color: "var(--text-secondary)",
              }}
            >
              Select any citation, graph node, pipeline stage, or RSI candidate to inspect its
              metadata.
            </div>
          ))}

        {activeDrawer === "appearance" && (
          <div className="space-y-2">
            {(
              [
                [
                  "reducedMotion",
                  "Reduced motion",
                  "Disable transitions and animated edge flow.",
                ],
                [
                  "lowPerfMode",
                  "Low-performance mode",
                  "Cap canvas DPR to 1x and simplify graph rendering.",
                ],
                [
                  "progressiveLabels",
                  "Progressive zoom labels",
                  "Only show labels on hubs, hovered, or selected nodes.",
                ],
              ] as const
            ).map(([key, title, desc]) => (
              <label
                key={key}
                className="flex cursor-pointer items-start justify-between gap-3 rounded-[6px] border p-3"
                style={{
                  backgroundColor: "var(--background)",
                  borderColor: "var(--border)",
                }}
              >
                <div>
                  <div className="font-medium" style={{ color: "var(--text-primary)" }}>
                    {title}
                  </div>
                  <div className="mt-0.5 text-[12px]" style={{ color: "var(--text-secondary)" }}>
                    {desc}
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={appearance[key]}
                  onChange={(e) => onUpdateAppearance({ [key]: e.target.checked })}
                  className="mt-1 accent-[var(--primary)]"
                />
              </label>
            ))}
          </div>
        )}
      </div>
    </aside>
  );
}
