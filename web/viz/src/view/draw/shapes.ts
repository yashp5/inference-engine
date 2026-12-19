/**
 * Canvas drawing as data: layout functions return shapes in CSS pixels with
 * colours named by design token ("ink", "hue-3", "critical"), and paint()
 * resolves and draws them. Layout stays pure, so it is tested without a DOM.
 */
export type Shape =
  | { type: "fill"; x: number; y: number; w: number; h: number; color: string; alpha: number; radius?: number }
  | {
      type: "stroke";
      x: number;
      y: number;
      w: number;
      h: number;
      color: string;
      alpha: number;
      width: number;
      radius: number;
      dash?: number[];
    }
  | { type: "line"; x: number; y: number; h: number; color: string; alpha: number }
  /** A polyline through [x0, y0, x1, y1, …]. */
  | { type: "path"; points: number[]; color: string; alpha: number; width: number };

export function clamp01(t: number): number {
  return Math.min(Math.max(t, 0), 1);
}

/** A stroke drawn inside the box, like a CSS border. */
export function innerStroke(
  box: { x: number; y: number; w: number; h: number },
  style: { color: string; width: number; radius: number; alpha?: number; dash?: number[] },
): Shape {
  const half = style.width / 2;
  return {
    type: "stroke",
    x: box.x + half,
    y: box.y + half,
    w: box.w - style.width,
    h: box.h - style.width,
    color: style.color,
    alpha: style.alpha ?? 1,
    width: style.width,
    radius: Math.max(style.radius - half, 0),
    dash: style.dash,
  };
}

/** Size the canvas backing store for devicePixelRatio and draw the shapes. */
export function paint(
  canvas: HTMLCanvasElement,
  size: { width: number; height: number },
  shapes: readonly Shape[],
  resolve: (token: string) => string,
): void {
  const dpr = window.devicePixelRatio || 1;
  const width = Math.round(size.width * dpr);
  const height = Math.round(size.height * dpr);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
    canvas.style.width = `${size.width}px`;
    canvas.style.height = `${size.height}px`;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, size.width, size.height);

  for (const shape of shapes) {
    if (shape.alpha <= 0) continue;
    ctx.globalAlpha = shape.alpha;
    switch (shape.type) {
      case "fill":
        if (shape.w <= 0 || shape.h <= 0) break;
        ctx.fillStyle = resolve(shape.color);
        ctx.beginPath();
        ctx.roundRect(shape.x, shape.y, shape.w, shape.h, shape.radius ?? 0);
        ctx.fill();
        break;
      case "stroke":
        ctx.strokeStyle = resolve(shape.color);
        ctx.lineWidth = shape.width;
        ctx.setLineDash(shape.dash ?? []);
        ctx.beginPath();
        ctx.roundRect(shape.x, shape.y, shape.w, shape.h, shape.radius);
        ctx.stroke();
        ctx.setLineDash([]);
        break;
      case "path":
        if (shape.points.length < 4) break;
        ctx.strokeStyle = resolve(shape.color);
        ctx.lineWidth = shape.width;
        ctx.lineJoin = "round";
        ctx.beginPath();
        ctx.moveTo(shape.points[0], shape.points[1]);
        for (let i = 2; i < shape.points.length; i += 2) ctx.lineTo(shape.points[i], shape.points[i + 1]);
        ctx.stroke();
        break;
      case "line":
        ctx.fillStyle = resolve(shape.color);
        // snap a 1px rule to the device pixel grid so ticks stay crisp
        ctx.fillRect(Math.round(shape.x * dpr) / dpr, shape.y, 1, shape.h);
        break;
    }
  }
  ctx.globalAlpha = 1;
}
