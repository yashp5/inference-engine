import { readFileSync, readdirSync } from "node:fs";
import { afterEach, expect, test, vi } from "vitest";
import { assignHues, PALETTE_SIZE } from "../src/model/colors";
import { ReplayCursor } from "../src/model/cursor";
import { splitWaiting } from "../src/model/state";
import { buildTrace, fetchCatalog, loadTrace } from "../src/trace/load";

const publicDir = new URL("../public/traces/", import.meta.url);
const edgeDir = new URL("../fixtures/edges/", import.meta.url);
const read = (url: URL) => readFileSync(url, "utf8");
const catalog: { file: string }[] = JSON.parse(read(new URL("index.json", publicDir)));

const allTraces = [
  ...catalog.map(entry => new URL(entry.file, publicDir)),
  ...readdirSync(edgeDir).filter(f => f.endsWith(".jsonl")).map(f => new URL(f, edgeDir)),
];

test.each(allTraces.map(url => [url.pathname.split("/").at(-1)!, url] as const))(
  "%s loads with no invariant violations",
  (_, url) => {
    const trace = buildTrace(read(url));
    expect([...trace.timeline.violations]).toEqual([]);
    expect(trace.timeline.group(trace.timeline.length)).toBeUndefined();
  },
);

test.each(catalog.map(entry => [entry.file] as const))(
  "live requests never share a hue in %s",
  file => {
    const trace = buildTrace(read(new URL(file, publicDir)));
    const cursor = new ReplayCursor(trace.timeline);
    for (let step = 0; step <= trace.timeline.length; step += 1) {
      const state = cursor.at(step);
      const live = [
        ...state.slots.flatMap(slot => (slot ? [slot.requestId] : [])),
        ...state.waiting,
      ];
      const hues = live.map(id => trace.hues.get(id));
      expect(hues.every(h => h !== undefined && h < PALETTE_SIZE)).toBe(true);
      expect(new Set(hues).size).toBe(hues.length);
    }
  },
);

test("hues are shared, not invented, when more requests are live than the palette holds", () => {
  const trace = buildTrace(read(new URL(catalog[0].file, publicDir)));
  // Re-derive from the same groups with a tiny palette.
  const groups = Array.from({ length: trace.timeline.length }, (_, i) => trace.timeline.group(i)!);
  const hues = assignHues(groups, 2);
  expect(new Set(hues.values())).toEqual(new Set([0, 1]));
});

test("the cursor matches seek for steps, repeats and jumps, and reuses its state", () => {
  const trace = buildTrace(read(new URL(catalog[0].file, publicDir)));
  const cursor = new ReplayCursor(trace.timeline);
  const end = trace.timeline.length;
  for (const step of [0, 1, 2, 3, 3, 120, 121, 60, end, 0, end - 1, end]) {
    expect(cursor.at(step)).toEqual(trace.timeline.seek(step));
  }
  expect(cursor.at(end)).toBe(cursor.at(end));
  expect(() => cursor.at(end + 1)).toThrow(RangeError);
});

test("queued requests are a prefix of arrivals and in-flight ones follow", () => {
  const trace = buildTrace(read(new URL(catalog[0].file, publicDir)));
  const cursor = new ReplayCursor(trace.timeline);
  let sawInFlight = false;
  for (let step = 1; step <= trace.timeline.length; step += 1) {
    const state = cursor.at(step);
    const { queued, inFlight } = splitWaiting(state);
    expect([...queued, ...inFlight]).toEqual(state.waiting);
    sawInFlight ||= inFlight.length > 0;
  }
  expect(sawInFlight).toBe(true);
});

afterEach(() => vi.unstubAllGlobals());

test("fetchCatalog and loadTrace read from the base URL and report HTTP errors", async () => {
  const files: Record<string, string> = {
    "/t/index.json": read(new URL("index.json", publicDir)),
    "/t/evict.jsonl": read(new URL("evict.jsonl", edgeDir)),
  };
  vi.stubGlobal("fetch", async (url: string) =>
    url in files
      ? new Response(files[url])
      : new Response("nope", { status: 404, statusText: "Not Found" }),
  );

  expect(await fetchCatalog(undefined, "/t/")).toEqual(catalog);
  const trace = await loadTrace("evict.jsonl", undefined, "/t/");
  expect(trace).toMatchObject({ file: "evict.jsonl", header: { nSlots: 2 } });
  await expect(loadTrace("missing.jsonl", undefined, "/t/")).rejects.toThrow("404");
});
