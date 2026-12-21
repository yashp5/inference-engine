import type { StepEffects } from "../model/effects";
import type { ReplayState } from "../model/state";
import type { LoadedTrace } from "../trace/load";
import { formatMs, hueVar } from "./reasons";
import { requestLabel } from "../model/labels";

const pct = (value: number, max: number) => `${max > 0 ? Math.min((value / max) * 100, 100) : 0}%`;

/**
 * One llama_decode call: the admitted prompt's prefill plus one decode token
 * per busy slot = batchTokens, and how long it took. Both bars share the
 * trace's largest step as their scale, so a prefill step visibly costs more.
 */
function StepAnatomy({ trace, state, effects }: { trace: LoadedTrace; state: ReplayState; effects: StepEffects }) {
  const step = state.stepIndex;
  const stats = step > 0 ? trace.timeline.group(step - 1)?.stats : undefined;
  const { peaks } = trace;

  if (!stats) {
    return (
      <section className="anatomy" aria-label="This step">
        <h2>This step</h2>
        <p className="quiet">{step === 0 ? "Before the first step." : "Step in progress: no stats yet."}</p>
      </section>
    );
  }

  const prefill = stats.prefillTokens;
  const decode = stats.batchTokens - prefill;
  const rollback = effects.rollback;
  const admitted = effects.prefill?.requestId;
  const prefillColor = rollback ? "var(--critical)" : hueVar(admitted ? trace.hues.get(admitted) : undefined);

  return (
    <section className="anatomy" aria-label="This step">
      <h2>This step</h2>
      <div className="bar" role="img" aria-label={`${prefill} prefill and ${decode} decode tokens`}>
        {prefill > 0 && (
          <div
            className={rollback ? "bar-seg rolled-back" : "bar-seg"}
            style={{ width: pct(prefill, peaks.batchTokens), background: prefillColor }}
          />
        )}
        {decode > 0 && <div className="bar-seg decode" style={{ width: pct(decode, peaks.batchTokens) }} />}
      </div>
      <p className="quiet">
        {prefill > 0 && (
          <>
            {prefill} prefill{admitted ? ` (${requestLabel(trace, admitted)})` : ""}
            {rollback && <span className="warning"> ✕ rolled back</span>} +{" "}
          </>
        )}
        {decode} decode = <span className="ink">{stats.batchTokens} tokens</span>
      </p>
      <div className="bar" role="img" aria-label={`step time ${formatMs(stats.stepTimeUs)}`}>
        <div className="bar-seg time" style={{ width: pct(stats.stepTimeUs, peaks.stepTimeUs) }} />
      </div>
      <p className="quiet">
        <span className="ink">{formatMs(stats.stepTimeUs)}</span> · longest {formatMs(peaks.stepTimeUs)}
      </p>
    </section>
  );
}

export default StepAnatomy;
