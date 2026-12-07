import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { groupSteps } from "../src/trace/group";
import { parseTrace } from "../src/trace/parse";

const catalogUrl = new URL("../public/traces/index.json", import.meta.url);
const catalog: { policy: string; file: string }[] = JSON.parse(readFileSync(catalogUrl, "utf8"));

test("the public catalog lists both batching policies", () => {
  expect(catalog.map(entry => entry.policy).sort()).toEqual(["continuous", "static"]);
});

const runs = [
  ...["continuous", "static"].map(policy => ({
    policy, count: 12, file: new URL(`../fixtures/${policy}-mixed-c8.jsonl`, import.meta.url),
  })),
  ...catalog.map(entry => ({
    policy: entry.policy, count: 160, file: new URL(entry.file, catalogUrl),
  })),
];

test.each(runs)("$policy trace loads and finishes all $count requests", ({ policy, count, file }) => {
  const { header, events } = parseTrace(readFileSync(file, "utf8"));
  expect(header).toMatchObject({
    version: 1,
    source: "recorder-py",
    policy,
  });

  const arrivals: string[] = [];
  const finishes: string[] = [];
  for (const event of events) {
    if (event.kind === "arrival") {
      arrivals.push(event.requestId);
    } else if (event.payload.$case === "finished") {
      finishes.push(event.payload.finished.requestId);
    }
  }

  expect(arrivals).toHaveLength(count);
  expect(new Set(arrivals).size).toBe(count);
  expect(finishes.sort()).toEqual(arrivals.sort());
  const steps = groupSteps(events);
  expect(steps.at(-1)?.stats).toMatchObject({
    activeSlots: 0, freeSlots: header.nSlots, waiting: 0, kvUsed: 0,
  });
});
