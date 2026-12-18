import { FinishReason } from "../gen/inference";

export interface ReasonStyle {
  label: string;
  /** A glyph, so the reason never rests on colour alone. */
  icon: string;
  /** CSS colour token. */
  color: string;
}

/** Finish reasons, per the design doc: EOS good, length neutral, cancelled grey, error critical. */
export function reasonStyle(reason: FinishReason): ReasonStyle {
  switch (reason) {
    case FinishReason.FINISH_REASON_EOS:
      return { label: "EOS", icon: "✓", color: "var(--good)" };
    case FinishReason.FINISH_REASON_LENGTH:
      return { label: "length", icon: "⇥", color: "var(--neutral)" };
    case FinishReason.FINISH_REASON_CANCELLED:
      return { label: "cancelled", icon: "⊘", color: "var(--muted)" };
    case FinishReason.FINISH_REASON_ERROR:
      return { label: "error", icon: "✕", color: "var(--critical)" };
    default:
      return { label: "unknown", icon: "?", color: "var(--muted)" };
  }
}

export function hueVar(hue: number | undefined): string {
  return hue === undefined ? "var(--axis)" : `var(--hue-${hue})`;
}

export function formatMs(us: number): string {
  const ms = us / 1000;
  return ms >= 100 ? `${Math.round(ms)} ms` : `${ms.toFixed(1)} ms`;
}
