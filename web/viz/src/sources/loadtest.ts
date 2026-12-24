/**
 * The Go server's /v1/loadtest API (-loadtest): start a closed-loop load
 * test against the engine being watched, follow it, stop it.
 */

export interface LoadSpec {
  model?: string;
  concurrency: number;
  requests: number;
  /** tokens:weight mix, e.g. "16:0.8,256:0.2" */
  max_tokens: string;
  /** tokens:weight mix; empty sends a 5-token prompt */
  prompt_tokens: string;
}

export interface LoadStatus {
  state: "idle" | "running" | "done" | "stopped";
  spec?: LoadSpec;
  wall_ms: number;
  sent: number;
  ok: number;
  rejected: number;
  timed_out: number;
  failed: number;
  p50_ms: number;
  p95_ms: number;
  last_error?: string;
}

export const DEFAULT_SPEC: Omit<LoadSpec, "model"> = {
  concurrency: 8,
  requests: 24,
  max_tokens: "16:0.8,256:0.2",
  prompt_tokens: "8:0.35,64:0.3,160:0.2,240:0.15",
};

/** Thrown when the server has no /v1/loadtest (started without -loadtest). */
export class LoadTestOff extends Error {}

export function loadTestUrl(origin: string): string {
  return new URL("/v1/loadtest", origin).toString();
}

async function call(origin: string, method: string, body?: LoadSpec): Promise<LoadStatus> {
  const res = await fetch(loadTestUrl(origin), {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (res.status === 404 || res.status === 405) throw new LoadTestOff("load tests are off on this server");
  const json: unknown = await res.json().catch(() => ({}));
  if (!res.ok) {
    const error = (json as { error?: string }).error;
    throw new Error(error ?? `HTTP ${res.status}`);
  }
  return json as LoadStatus;
}

export const loadStatus = (origin: string) => call(origin, "GET");
export const startLoad = (origin: string, spec: LoadSpec) => call(origin, "POST", spec);
export const stopLoad = (origin: string) => call(origin, "DELETE");

/** "12/24 sent · 10 ok · 2 rejected · 3.1 s", plus latency once finished. */
export function describeLoad(s: LoadStatus): string {
  const total = s.spec?.requests ?? s.sent;
  const parts = [`${s.sent}/${total} sent`, `${s.ok} ok`];
  if (s.rejected) parts.push(`${s.rejected} rejected`);
  if (s.timed_out) parts.push(`${s.timed_out} timed out`);
  if (s.failed) parts.push(`${s.failed} failed`);
  parts.push(`${(s.wall_ms / 1000).toFixed(1)} s`);
  if (s.state !== "running" && s.ok > 0) parts.push(`p50 ${s.p50_ms} ms · p95 ${s.p95_ms} ms`);
  return parts.join(" · ");
}
