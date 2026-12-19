import { FinishReason } from "../gen/inference";

export interface ReasonStyle {
  label: string;
  /** A glyph, so the reason never rests on colour alone. */
  icon: string;
  /** Design token name, for canvas (theme.tokenColor). */
  token: string;
  /** CSS colour, for the DOM. */
  color: string;
}

/** Finish reasons, per the design doc: EOS good, length neutral, cancelled grey, error critical. */
export function reasonStyle(reason: FinishReason): ReasonStyle {
  switch (reason) {
    case FinishReason.FINISH_REASON_EOS:
      return { label: "EOS", icon: "✓", token: "good", color: "var(--good)" };
    case FinishReason.FINISH_REASON_LENGTH:
      return { label: "length", icon: "⇥", token: "neutral", color: "var(--neutral)" };
    case FinishReason.FINISH_REASON_CANCELLED:
      return { label: "cancelled", icon: "⊘", token: "muted", color: "var(--muted)" };
    case FinishReason.FINISH_REASON_ERROR:
      return { label: "error", icon: "✕", token: "critical", color: "var(--critical)" };
    default:
      return { label: "unknown", icon: "?", token: "muted", color: "var(--muted)" };
  }
}

/** The design token of a request hue; axis grey when it has none. */
export function hueToken(hue: number | undefined): string {
  return hue === undefined ? "axis" : `hue-${hue}`;
}

export function hueVar(hue: number | undefined): string {
  return `var(--${hueToken(hue)})`;
}

export function formatMs(us: number): string {
  const ms = us / 1000;
  return ms >= 100 ? `${Math.round(ms)} ms` : `${ms.toFixed(1)} ms`;
}
