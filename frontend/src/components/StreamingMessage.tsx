import React, { memo, useMemo } from "react";
import { motion } from "framer-motion";

type InlineToken =
  | { kind: "code"; value: string }
  | { kind: "citation"; value: string; num: number }
  | { kind: "word"; value: string }
  | { kind: "space"; value: string };

type Block =
  | { kind: "fenced_code"; lang: string; content: string }
  | { kind: "prose"; content: string };

const FLUID_INK_INITIAL = { opacity: 0, y: 3, filter: "blur(2px)" };
const FLUID_INK_ANIMATE = { opacity: 1, y: 0, filter: "blur(0px)" };
const FLUID_INK_TRANSITION = { duration: 0.15, ease: "easeOut" as const };

function splitBlocks(raw: string): Block[] {
  const blocks: Block[] = [];
  const lines = raw.split("\n");
  let inCode = false;
  let lang = "";
  let buffer: string[] = [];

  for (const line of lines) {
    const trimmed = line.trimStart();
    if (trimmed.startsWith("```")) {
      if (!inCode) {
        if (buffer.length > 0) {
          blocks.push({ kind: "prose", content: buffer.join("\n") });
          buffer = [];
        }
        inCode = true;
        lang = trimmed.slice(3).trim();
      } else {
        blocks.push({ kind: "fenced_code", lang, content: buffer.join("\n") });
        buffer = [];
        inCode = false;
        lang = "";
      }
    } else {
      buffer.push(line);
    }
  }

  if (buffer.length > 0 || inCode) {
    blocks.push(
      inCode
        ? { kind: "fenced_code", lang, content: buffer.join("\n") }
        : { kind: "prose", content: buffer.join("\n") }
    );
  }

  return blocks;
}

function tokenizeProse(text: string): InlineToken[] {
  const tokens: InlineToken[] = [];
  const pattern = /(`[^`\n]+`|\[\d+\]|\s+|\S+)/g;
  let match: RegExpExecArray | null;

  while ((match = pattern.exec(text)) !== null) {
    const seg = match[0];
    if (seg.startsWith("`") && seg.endsWith("`") && seg.length >= 2) {
      tokens.push({ kind: "code", value: seg.slice(1, -1) });
    } else if (/^\[\d+\]$/.test(seg)) {
      tokens.push({
        kind: "citation",
        value: seg,
        num: Number(seg.slice(1, -1)),
      });
    } else if (/^\s+$/.test(seg)) {
      tokens.push({ kind: "space", value: seg });
    } else {
      tokens.push({ kind: "word", value: seg });
    }
  }

  return tokens;
}

export function NeonStreamingCaret() {
  return (
    <span
      aria-hidden="true"
      className="inline-block w-2 h-4 ml-1 rounded-[2px] bg-emerald-400 shadow-[0_0_8px_#34D399] animate-pulse align-middle"
    />
  );
}

export const StreamingMessage = memo(function StreamingMessage({
  id,
  content,
  isStreaming,
  colorTheme = "light",
  highlightedCitation = null,
  onSelectCitation,
}: {
  id: string;
  content: string;
  isStreaming: boolean;
  colorTheme?: "light" | "dark";
  highlightedCitation?: number | null;
  onSelectCitation: (citationNumber: number) => void;
}) {
  const blocks = useMemo(() => splitBlocks(content), [content]);

  const badgeClass =
    colorTheme === "dark"
      ? "bg-emerald-950/80 border border-emerald-500/30 text-emerald-300 font-mono text-xs px-1.5 py-0.5 rounded"
      : "bg-emerald-50 border border-emerald-500/30 text-emerald-800 font-mono text-xs px-1.5 py-0.5 rounded";

  if (!content && isStreaming) {
    return (
      <div className="text-[15px] leading-[1.72]" style={{ color: "var(--text-muted)" }}>
        Retrieving evidence and synthesizing grounded response...
        <NeonStreamingCaret />
      </div>
    );
  }

  return (
    <div
      className="space-y-3 text-[15px] leading-[1.72]"
      style={{ color: "var(--text-primary)" }}
    >
      {blocks.map((block, blockIdx) => {
        const isLastBlock = blockIdx === blocks.length - 1;

        if (block.kind === "fenced_code") {
          return (
            <pre
              key={`${id}-code-${blockIdx}`}
              className={`overflow-x-auto rounded-xl border p-3.5 font-mono text-xs ${
                colorTheme === "dark"
                  ? "border-emerald-500/20 bg-neutral-950/90 text-emerald-200"
                  : "border-emerald-700/20 bg-neutral-900 text-emerald-200"
              }`}
            >
              {block.lang && (
                <div className="mb-1.5 text-[10px] uppercase tracking-wider text-neutral-400">
                  {block.lang}
                </div>
              )}
              <code>
                {block.content}
                {isStreaming && isLastBlock && <NeonStreamingCaret />}
              </code>
            </pre>
          );
        }

        const tokens = tokenizeProse(block.content);

        return (
          <p key={`${id}-prose-${blockIdx}`} className="whitespace-pre-wrap">
            {tokens.map((tok, tokIdx) => {
              const tokenKey = `${id}-${blockIdx}-${tokIdx}`;

              if (tok.kind === "space") {
                return <React.Fragment key={tokenKey}>{tok.value}</React.Fragment>;
              }

              if (tok.kind === "code") {
                return (
                  <motion.code
                    key={tokenKey}
                    initial={isStreaming ? FLUID_INK_INITIAL : false}
                    animate={FLUID_INK_ANIMATE}
                    transition={FLUID_INK_TRANSITION}
                    className={`${badgeClass} inline-block align-baseline`}
                  >
                    {tok.value}
                  </motion.code>
                );
              }

              if (tok.kind === "citation") {
                const isActive = highlightedCitation === tok.num;
                return (
                  <motion.button
                    key={tokenKey}
                    type="button"
                    initial={isStreaming ? FLUID_INK_INITIAL : false}
                    animate={FLUID_INK_ANIMATE}
                    transition={FLUID_INK_TRANSITION}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectCitation(tok.num);
                    }}
                    className={`${badgeClass} mx-0.5 inline-flex items-center align-baseline transition-colors cursor-pointer ${
                      isActive ? "ring-2 ring-emerald-400/60" : "hover:border-emerald-400/60"
                    }`}
                  >
                    {tok.value}
                  </motion.button>
                );
              }

              if (!isStreaming) {
                return <React.Fragment key={tokenKey}>{tok.value}</React.Fragment>;
              }

              return (
                <motion.span
                  key={tokenKey}
                  initial={FLUID_INK_INITIAL}
                  animate={FLUID_INK_ANIMATE}
                  transition={FLUID_INK_TRANSITION}
                  className="inline-block"
                >
                  {tok.value}
                </motion.span>
              );
            })}
            {isStreaming && isLastBlock && <NeonStreamingCaret />}
          </p>
        );
      })}
    </div>
  );
});
