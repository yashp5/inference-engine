import { motion } from "framer-motion";
import { useMemo } from "react";
import type { ReplayState } from "../model/state";
import type { LoadedTrace } from "../trace/load";
import { formatMs, reasonStyle } from "./reasons";
import { requestLabel } from "../model/labels";

interface CompletedListProps {
  trace: LoadedTrace;
  state: ReplayState;
}

const MAX_ROWS = 40;

function CompletedList({ trace, state }: CompletedListProps) {
  const ttft = useMemo(
    () => new Map(trace.spans.map((span) => [span.requestId, span.ttftUs])),
    [trace],
  );
  const rows = state.completed.slice(-MAX_ROWS).reverse();

  return (
    <section className="completed" aria-label="Completed requests">
      <h2>
        Completed <span className="quiet">{state.completedCount}</span>
      </h2>
      {rows.length === 0 ? (
        <p className="empty">none yet</p>
      ) : (
        <ol className="done-list">
          {rows.map((done) => {
            const reason = reasonStyle(done.reason);
            const firstToken = ttft.get(done.requestId);
            return (
              <motion.li key={done.requestId} layoutId={done.requestId} layout="position" className="done">
                <span className="dot" style={{ background: reason.color }} aria-hidden />
                <span>
                  {requestLabel(trace, done.requestId)} · {reason.icon} {reason.label}
                </span>
                <span className="done-meta quiet">
                  {firstToken !== undefined && `TTFT ${formatMs(firstToken)} · `}
                  {done.tokensGenerated} tokens · slot {done.slotId}
                </span>
              </motion.li>
            );
          })}
        </ol>
      )}
      {state.completedCount > MAX_ROWS && <p className="quiet">latest {MAX_ROWS} shown</p>}
    </section>
  );
}

export default CompletedList;
