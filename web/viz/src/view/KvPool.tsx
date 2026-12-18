import type { ReplayState } from "../model/state";
import type { LoadedTrace } from "../trace/load";

/** kv_used over n_ctx = n_slots × per_seq_ctx: the engine's whole KV budget. */
function KvPool({ trace, state }: { trace: LoadedTrace; state: ReplayState }) {
  const nCtx = trace.header.nSlots * trace.header.perSeqCtx;
  const used = state.stats?.kvUsed ?? 0;
  const share = Math.min(used / nCtx, 1);
  return (
    <section className="kv-pool" aria-label="KV pool">
      <h2>KV pool</h2>
      <div
        className="meter"
        role="meter"
        aria-valuemin={0}
        aria-valuemax={nCtx}
        aria-valuenow={used}
        aria-label="KV cells in use"
      >
        <div className="meter-fill" style={{ width: `${share * 100}%` }} />
      </div>
      <p className="quiet">
        kv_used / n_ctx · {used.toLocaleString()} / {nCtx.toLocaleString()} ({Math.round(share * 100)}%)
      </p>
    </section>
  );
}

export default KvPool;
