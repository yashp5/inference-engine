import { TIME_SPEEDS } from "../playback/sync";
import type { SpeedOptions } from "./Header";

/** Real-time multipliers for a playback in trace microseconds (playback/sync). */
export const REAL_TIME_SPEEDS: SpeedOptions = {
  values: TIME_SPEEDS.map((x) => x * 1_000_000),
  label: (usPerSecond) => `${usPerSecond / 1_000_000}×`,
  unit: "real time",
  name: "Speed, times real time",
};

export function seconds(us: number): string {
  return `${(us / 1_000_000).toFixed(2)} s`;
}
