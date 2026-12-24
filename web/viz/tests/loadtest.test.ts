import { expect, test } from "vitest";
import { describeLoad, loadTestUrl } from "../src/sources/loadtest";
import type { LoadStatus } from "../src/sources/loadtest";

const base: LoadStatus = {
  state: "running", wall_ms: 1234, sent: 12, ok: 10, rejected: 0, timed_out: 0, failed: 0, p50_ms: 0, p95_ms: 0,
  spec: { concurrency: 8, requests: 24, max_tokens: "16:1", prompt_tokens: "" },
};

test("load test status reads as one line", () => {
  expect(describeLoad(base)).toBe("12/24 sent · 10 ok · 1.2 s");
  expect(describeLoad({ ...base, state: "done", sent: 24, ok: 22, rejected: 2, p50_ms: 200, p95_ms: 900 })).toBe(
    "24/24 sent · 22 ok · 2 rejected · 1.2 s · p50 200 ms · p95 900 ms",
  );
});

test("the API lives on the live origin, whatever its path", () => {
  expect(loadTestUrl("http://localhost:8080")).toBe("http://localhost:8080/v1/loadtest");
  expect(loadTestUrl("http://localhost:8080/x?gapEvery=3")).toBe("http://localhost:8080/v1/loadtest");
});
