import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent } from "react";
import { occupancy } from "../model/derive";
import type { Playback } from "../playback/store";
import type { LoadedTrace } from "../trace/load";
import { axisTicks, createAxis, drawHistory, historyLayout, hitTest } from "./draw/drawHistory";
import type { AxisMode, HistoryAxis, HistoryHit } from "./draw/drawHistory";
import { paint } from "./draw/shapes";
import { onThemeChange, tokenColor } from "./draw/theme";
import { formatMs, hueToken, reasonStyle } from "./reasons";
import { requestLabel } from "../model/labels";

function axisX(axis: HistoryAxis, width: number, position: number): number {
  return ((axis.at(position) - axis.lo) / (axis.hi - axis.lo)) * width;
}

function Tooltip({ trace, hit }: { trace: LoadedTrace; hit: HistoryHit }) {
  if (hit.kind === "span") {
    const { span } = hit;
    const reason = span.reason !== undefined ? reasonStyle(span.reason) : undefined;
    return (
      <>
        <strong>{requestLabel(trace, span.requestId)}</strong> · slot {span.slotId}
        <div className="quiet">
          steps {span.admitStep + 1}–{span.finishStep !== undefined ? span.finishStep + 1 : "end"}
          {reason && (
            <>
              {" "}· <span style={{ color: reason.color }}>{reason.icon}</span> {reason.label}
            </>
          )}
          {span.tokens !== undefined && ` · ${span.tokens} tokens`}
          {span.ttftUs !== undefined && ` · TTFT ${formatMs(span.ttftUs)}`}
        </div>
      </>
    );
  }
  if (hit.kind === "step") {
    const stats = trace.timeline.group(hit.step)?.stats;
    if (!stats) return null;
    const decode = stats.batchTokens - stats.prefillTokens;
    return (
      <>
        <strong>Step {hit.step + 1}</strong>
        <div className="quiet">
          {stats.prefillTokens > 0 && `${stats.prefillTokens} prefill + `}
          {decode} decode = {stats.batchTokens} tokens · {formatMs(stats.stepTimeUs)}
        </div>
      </>
    );
  }
  return null;
}

/**
 * The whole run at a glance: slots × steps with a bar per request, tokens
 * and step time per step below, and a playhead. Click or drag to seek.
 */
interface HistoryProps {
  trace: LoadedTrace;
  playback: Playback;
  /**
   * Comparison view: lock the axis to wall clock over this shared range
   * (trace microseconds), and seek by time so a click past this trace's
   * end still moves the shared clock there.
   */
  shared?: { range: { lo: number; hi: number; clip?: boolean }; seekTime: (us: number) => void; note?: string };
}

function History({ trace, playback, shared }: HistoryProps) {
  const { nSlots } = trace.header;
  const length = trace.timeline.length;
  const [chosenMode, setMode] = useState<AxisMode>("steps");
  const mode = shared ? "wall" : chosenMode;
  const range = shared?.range;
  const axis = useMemo(
    () => createAxis(mode, trace.clock, length, range),
    // range is compared by value: a fresh object each render must not redraw
    [mode, trace, length, range?.lo, range?.hi, range?.clip], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const layout = historyLayout(nSlots);
  const busy = useMemo(() => occupancy(trace.spans, nSlots, length), [trace, nSlots, length]);

  const plotRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const playheadRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [hover, setHover] = useState<{ hit: HistoryHit; x: number; y: number }>();
  const drag = useRef<{ resume: boolean }>(undefined);

  useLayoutEffect(() => {
    const plot = plotRef.current;
    if (!plot) return;
    const measure = () => setWidth(plot.clientWidth);
    measure();
    const resize = new ResizeObserver(measure);
    resize.observe(plot);
    return () => resize.disconnect();
  }, []);

  // The base layer: redrawn on resize, theme or axis change, never per frame.
  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width <= 0) return;
    const draw = () =>
      paint(
        canvas,
        { width, height: layout.height },
        drawHistory({
          spans: trace.spans,
          hue: (id) => hueToken(trace.hues.get(id)),
          nSlots,
          stats: (step) => trace.timeline.group(step)?.stats,
          peaks: trace.peaks,
          axis,
          width,
        }),
        tokenColor,
      );
    draw();
    return onThemeChange(draw);
  }, [trace, axis, width, nSlots, layout.height]);

  // The playhead follows every frame without re-rendering React.
  useLayoutEffect(() => {
    const place = () => {
      const x = axisX(axis, width, playback.getSnapshot().position);
      if (playheadRef.current) playheadRef.current.style.transform = `translateX(${x}px)`;
    };
    place();
    return playback.subscribe(place);
  }, [playback, axis, width]);

  useEffect(() => () => {
    // unmounted mid-drag: leave playback as the user had it
    if (drag.current) playback.setScrubbing(false);
  }, [playback]);

  const locate = (e: PointerEvent<HTMLDivElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - box.left;
    const y = e.clientY - box.top;
    const value = axis.lo + (Math.min(Math.max(x, 0), width) / width) * (axis.hi - axis.lo);
    return { x, y, value, hit: hitTest(trace.spans, nSlots, axis, width, x, y) };
  };
  const seekTo = ({ value, hit }: ReturnType<typeof locate>) => {
    if (shared) shared.seekTime(value);
    else playback.seek(Math.round(hit.position));
  };

  const onDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || width <= 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { resume: playback.getSnapshot().playing };
    playback.pause();
    playback.setScrubbing(true);
    seekTo(locate(e));
  };
  const onMove = (e: PointerEvent<HTMLDivElement>) => {
    const where = locate(e);
    if (drag.current) seekTo(where);
    setHover(where.hit.kind === "none" ? undefined : where);
  };
  const onUp = () => {
    if (!drag.current) return;
    playback.setScrubbing(false);
    if (drag.current.resume) playback.play();
    drag.current = undefined;
  };

  const ticks = width > 0 ? axisTicks(axis, width) : [];

  return (
    <section className="history" aria-label="History">
      <div className="history-head">
        <h2>History</h2>
        {/* the comparison's metrics table gives the time-weighted figure instead */}
        {!shared && <span className="quiet small">slots busy {Math.round(busy * 100)}% of the steps</span>}
        {!shared && <div className="axis-toggle" role="group" aria-label="x axis">
          <span className="quiet">x axis</span>
          {(["steps", "wall"] as const).map((m) => (
            <button key={m} type="button" className="text-button" aria-pressed={mode === m} onClick={() => setMode(m)}>
              {m === "steps" ? "steps" : "wall clock"}
            </button>
          ))}
        </div>}
      </div>
      <div className="history-body">
        <div className="history-labels quiet" style={{ height: layout.height }} aria-hidden>
          <span style={{ top: 0, height: layout.lanesHeight }}>slots 0–{nSlots - 1}</span>
          <span style={{ top: layout.tokensTop, height: 28 }}>tokens</span>
          <span style={{ top: layout.timeTop, height: 28 }}>step time</span>
        </div>
        <div>
          <div
            ref={plotRef}
            className="history-plot"
            style={{ height: layout.height }}
            role="slider"
            aria-label="Seek in the run"
            aria-valuemin={0}
            aria-valuemax={length}
            tabIndex={-1}
            onPointerDown={onDown}
            onPointerMove={onMove}
            onPointerUp={onUp}
            onPointerCancel={onUp}
            onPointerLeave={() => setHover(undefined)}
          >
            <canvas ref={canvasRef} aria-hidden />
            <div ref={playheadRef} className="playhead" aria-hidden />
            {hover && (
              <div
                className="history-tip"
                role="tooltip"
                style={{ left: Math.min(Math.max(hover.x, 90), Math.max(width - 90, 90)), top: hover.y }}
              >
                <Tooltip trace={trace} hit={hover.hit} />
              </div>
            )}
          </div>
          <div className="history-ticks quiet" aria-hidden>
            {ticks.map((t) => (
              <span key={t.label} style={{ left: t.x }}>
                {t.label}
              </span>
            ))}
          </div>
        </div>
      </div>
      <p className="legend quiet">
        Each bar is a request in its slot, from admission to finish; a grey gap is an idle slot. Tokens per step:
        prefill (dark) on top of decode (light). Step time peaks at {formatMs(trace.peaks.stepTimeUs)}.
        {mode === "wall" && " Wall clock shows the engine's idle gaps between steps."}
        {shared && ` ${shared.note ?? "Both runs share this time axis."}`} Click or drag to seek.
      </p>
    </section>
  );
}

export default History;
