import type { Shape } from "./shapes";
import { clamp01, innerStroke } from "./shapes";

/**
 * One slot's KV track: perSeqCtx cells, prompt [0, P) solid, generated
 * [P, kv) tinted, the rest an empty grid with a tick every `tick` cells.
 * Everything this step computed is outlined; its effects play out over
 * progress p ∈ [0, 1] (playback/progress).
 */
export interface TrackScene {
  perSeqCtx: number;
  tick: number;
  /** The slot's request, if busy after this step. */
  active?: {
    hue: string;
    prompt: number;
    kv: number;
    /** Admitted this step: its prompt sweeps in, outlined. */
    prefill: boolean;
    /** Its newest cell was decoded this step: outlined. */
    decode: boolean;
  };
  /** The request that left this slot in this step. */
  finished?: {
    hue: string;
    prompt: number;
    kv: number;
    /** Token of the finish reason's status colour. */
    reason: string;
    /** Evicted under KV pressure: the whole row flashes. */
    evicted: boolean;
  };
}

/** The canvas extends this far past the track on every side, for outlines. */
export const TRACK_PAD = 4;
export const TRACK_HEIGHT = 18;

const PROMPT_ALPHA = 0.85;
const GENERATED_ALPHA = 0.35;

/** Prefill sweeps across the prompt in the first 60% of the step. */
export function sweep(p: number): number {
  const t = clamp01(p / 0.6);
  return 1 - (1 - t) ** 3;
}

/** A finish flashes up fast and decays by 40% of the step. */
export function flash(p: number): number {
  if (p <= 0) return 0;
  return p < 0.08 ? p / 0.08 : clamp01(1 - (p - 0.08) / 0.32);
}

/** A finished request's cells fade out between 20% and 85% of the step. */
export function fade(p: number): number {
  const t = clamp01((p - 0.2) / 0.65);
  return 1 - t * t * (3 - 2 * t);
}

/** Whether a scene changes with progress, so it must redraw every frame. */
export function isAnimated(scene: TrackScene): boolean {
  return !!scene.active?.prefill || !!scene.finished;
}

export function drawGrid(scene: TrackScene, width: number, p: number): Shape[] {
  const shapes: Shape[] = [];
  const x0 = TRACK_PAD;
  const y0 = TRACK_PAD;
  const h = TRACK_HEIGHT;
  const w = Math.max(width, 0);
  const x = (cells: number) => x0 + (Math.min(Math.max(cells, 0), scene.perSeqCtx) / scene.perSeqCtx) * w;
  const track = { x: x0, y: y0, w, h };
  const { active, finished } = scene;

  // KV cells: a slot's two fills, prompt and generated, with a 1px surface gap.
  const cells = (hue: string, prompt: number, kv: number, alpha: number) => {
    if (prompt > 0) {
      shapes.push({ type: "fill", x: x0, y: y0, w: Math.max(x(prompt) - x0, 2), h, color: hue, alpha: PROMPT_ALPHA * alpha });
    }
    if (kv > prompt) {
      const left = x(prompt) + (prompt > 0 ? 1 : 0);
      shapes.push({ type: "fill", x: left, y: y0, w: Math.max(x(kv) - left, 1), h, color: hue, alpha: GENERATED_ALPHA * alpha });
    }
  };

  if (active) {
    for (let cell = scene.tick; cell < scene.perSeqCtx; cell += scene.tick) {
      shapes.push({ type: "line", x: x(cell), y: y0, h, color: "grid", alpha: 1 });
    }
    const prompt = active.prefill ? Math.round(active.prompt * sweep(p)) : active.prompt;
    cells(active.hue, prompt, active.prefill ? prompt : active.kv, 1);
    shapes.push(innerStroke(track, { color: "grid", width: 1, radius: 3 }));
  } else {
    shapes.push(innerStroke(track, { color: "axis", width: 1, radius: 3, dash: [3, 3] }));
  }

  if (finished) {
    cells(finished.hue, finished.prompt, finished.kv, fade(p));
    const flashed = finished.evicted ? track : { x: x0, y: y0, w: Math.max(x(finished.kv) - x0, 2), h };
    shapes.push({ type: "fill", ...flashed, color: finished.reason, alpha: 0.55 * flash(p), radius: 2 });
    shapes.push(innerStroke({ x: x0 - 3, y: y0 - 3, w: w + 6, h: h + 6 }, { color: finished.reason, width: 2, radius: 5 }));
  }

  // Outlined = computed in this step's forward pass.
  const outline = (left: number, right: number) =>
    innerStroke({ x: left, y: y0 - 3, w: right - left, h: h + 6 }, { color: "ink", width: 1.25, radius: 3 });
  if (active?.prefill) {
    const prompt = Math.round(active.prompt * sweep(p));
    if (prompt > 0) shapes.push(outline(x0 - 2, Math.max(x(prompt), x0 + 2) + 2));
  } else if (active?.decode && active.kv > 0) {
    const left = x(active.kv - 1) - 2;
    shapes.push(outline(left, left + 6));
  }
  return shapes;
}

export type CellKind = "prompt" | "generated" | "empty";

export function cellKind(scene: TrackScene, cell: number): CellKind {
  const active = scene.active;
  if (!active || cell >= active.kv) return "empty";
  return cell < active.prompt ? "prompt" : "generated";
}

/** Cells either side of the hovered one in the Lens. */
export const LENS_RADIUS = 16;
export const LENS_CELL = 9;

/**
 * The hover Lens: 2·LENS_RADIUS + 1 cells around `center`, each LENS_CELL
 * px with a 1px gap, so single tokens are legible on a 512-cell row.
 */
export function drawLens(scene: TrackScene, center: number): Shape[] {
  const shapes: Shape[] = [];
  const size = LENS_CELL - 1;
  const first = center - LENS_RADIUS;
  const newest = scene.active?.decode ? scene.active.kv - 1 : undefined;
  for (let i = 0; i <= 2 * LENS_RADIUS; i += 1) {
    const cell = first + i;
    if (cell < 0 || cell >= scene.perSeqCtx) continue;
    const x = TRACK_PAD + i * LENS_CELL;
    const y = TRACK_PAD;
    const kind = cellKind(scene, cell);
    if (kind === "empty") {
      shapes.push(innerStroke({ x, y, w: size, h: size }, { color: "grid", width: 1, radius: 1.5 }));
    } else {
      const alpha = kind === "prompt" ? PROMPT_ALPHA : GENERATED_ALPHA + 0.15;
      shapes.push({ type: "fill", x, y, w: size, h: size, color: scene.active!.hue, alpha, radius: 1.5 });
    }
    if (cell > 0 && cell % scene.tick === 0) {
      shapes.push({ type: "line", x: x - 1, y: y - 3, h: size + 6, color: "axis", alpha: 1 });
    }
    if (cell === newest) {
      shapes.push(innerStroke({ x: x - 2, y: y - 2, w: size + 4, h: size + 4 }, { color: "ink", width: 1.25, radius: 2.5 }));
    }
    if (cell === center) {
      shapes.push({ type: "fill", x, y: y + size + 3, w: size, h: 2, color: "ink", alpha: 1 });
    }
  }
  return shapes;
}
