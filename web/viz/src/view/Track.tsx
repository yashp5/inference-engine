import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { PointerEvent } from "react";
import type { Progress } from "../playback/progress";
import { cellKind, drawGrid, drawLens, isAnimated, LENS_CELL, LENS_RADIUS, TRACK_HEIGHT, TRACK_PAD } from "./draw/drawGrid";
import type { TrackScene } from "./draw/drawGrid";
import { paint } from "./draw/shapes";
import { onThemeChange, tokenColor } from "./draw/theme";

/**
 * A slot's KV track on canvas. React renders it once per step; between steps
 * it redraws from the progress source, without re-rendering.
 */
function TrackCanvas({ scene, step, progress }: { scene: TrackScene; step: number; progress: Progress }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const sceneRef = useRef(scene);
  const stepRef = useRef(step);
  // One draw function for every trigger: a new scene, a frame, a resize, a theme switch.
  const drawRef = useRef(() => {});

  useLayoutEffect(() => {
    sceneRef.current = scene;
    stepRef.current = step;
    drawRef.current = () => {
      const canvas = canvasRef.current;
      const track = canvas?.parentElement;
      if (!canvas || !track) return;
      const width = track.clientWidth;
      paint(
        canvas,
        { width: width + 2 * TRACK_PAD, height: TRACK_HEIGHT + 2 * TRACK_PAD },
        drawGrid(sceneRef.current, width, progress.get()),
        tokenColor,
      );
    };
    drawRef.current();
  }, [scene, step, progress]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas?.parentElement) return;
    const resize = new ResizeObserver(() => drawRef.current());
    resize.observe(canvas.parentElement);
    const offProgress = progress.subscribe(() => {
      // On a step change, progress restarts before React renders the new
      // scene: leave the old one alone rather than replay its effects.
      if (progress.step() === stepRef.current && isAnimated(sceneRef.current)) drawRef.current();
    });
    const offTheme = onThemeChange(() => drawRef.current());
    return () => {
      resize.disconnect();
      offProgress();
      offTheme();
    };
  }, [progress]);

  return <canvas ref={canvasRef} className="track-canvas" aria-hidden />;
}

const LENS_WIDTH = (2 * LENS_RADIUS + 1) * LENS_CELL - 1 + 2 * TRACK_PAD;
const LENS_HEIGHT = LENS_CELL + 4 + 2 * TRACK_PAD;

function describeCell(scene: TrackScene, cell: number): string {
  const active = scene.active;
  switch (cellKind(scene, cell)) {
    case "prompt":
      return `prompt token ${cell + 1} of ${active!.prompt}`;
    case "generated":
      return `generated token ${cell - active!.prompt + 1}`;
    case "empty":
      return "empty";
  }
}

/** Magnified cells around the pointer: 9 px per token instead of ~1.4. */
function Lens({ scene, cell, left }: { scene: TrackScene; cell: number; left: number }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  useLayoutEffect(() => {
    const draw = () => {
      if (canvasRef.current) {
        paint(canvasRef.current, { width: LENS_WIDTH, height: LENS_HEIGHT }, drawLens(scene, cell), tokenColor);
      }
    };
    draw();
    return onThemeChange(draw);
  }, [scene, cell]);

  const used = scene.active?.kv ?? 0;
  return (
    <div className="lens" style={{ left }} role="tooltip">
      <canvas ref={canvasRef} aria-hidden />
      <div className="lens-caption">
        <strong>cell {cell}</strong> · {describeCell(scene, cell)}
        <span className="quiet"> · {used}/{scene.perSeqCtx} used</span>
      </div>
    </div>
  );
}

function Track({ scene, step, progress, label }: {
  scene: TrackScene;
  /** The step the scene shows. */
  step: number;
  progress: Progress;
  label: string;
}) {
  const [hover, setHover] = useState<{ cell: number; x: number; width: number }>();
  const onMove = (e: PointerEvent<HTMLDivElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const x = Math.min(Math.max(e.clientX - box.left, 0), box.width - 0.01);
    setHover({ cell: Math.floor((x / box.width) * scene.perSeqCtx), x, width: box.width });
  };
  // The lens sits above the pointer, kept inside the track where it fits.
  const lensLeft = hover && Math.max(Math.min(hover.x - LENS_WIDTH / 2, hover.width - LENS_WIDTH), 0);

  return (
    <div
      className={scene.active ? "track" : "track free"}
      role="img"
      aria-label={label}
      onPointerMove={onMove}
      onPointerLeave={() => setHover(undefined)}
    >
      <TrackCanvas scene={scene} step={step} progress={progress} />
      {!scene.active && <span className="free-label">free</span>}
      {hover && lensLeft !== undefined && <Lens scene={scene} cell={hover.cell} left={lensLeft} />}
    </div>
  );
}

export default Track;
