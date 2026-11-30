export type ColorThemeMode = "light" | "dark";

export const theme = {
  light: {
    bg: "#FAFAF8",
    sidebar: "#F3F2EE",
    surface: "#FFFFFF",
    surfaceSecondary: "#E3F2F0",
    primary: "#0F766E",
    primaryHover: "#0B5F58",
    sage: "#0F766E",
    textPrimary: "#1C1B18",
    textSecondary: "#5C5A53",
    textMuted: "#8A877E",
    border: "#E2E0D9",
    borderStrong: "#D0CEC5",
    error: "#B91C1C",
    errorSoft: "rgba(185, 28, 28, 0.08)",
    dotGrid: "#D8D6CE",
  },
  dark: {
    bg: "#111312",
    sidebar: "#141614",
    surface: "#181A18",
    surfaceSecondary: "#132B27",
    primary: "#0F766E",
    primaryHover: "#0B5F58",
    sage: "#2DD4BF",
    textPrimary: "#F2F1EC",
    textSecondary: "#B5B2A8",
    textMuted: "#85827A",
    border: "#2B2E2B",
    borderStrong: "#3A3E3A",
    error: "#F87171",
    errorSoft: "rgba(248, 113, 113, 0.12)",
    dotGrid: "#262926",
  },
  spacing: {
    unit: 4,
    xs: "4px",
    sm: "8px",
    md: "12px",
    lg: "16px",
    xl: "24px",
  },
  radius: {
    sm: "6px",
    md: "10px",
    lg: "16px",
  },
  typography: {
    fontSans:
      '"Inter", "Geist", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
    fontMono: '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace',
  },
} as const;

export type Theme = typeof theme;
