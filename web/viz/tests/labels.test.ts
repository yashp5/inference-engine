import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { requestLabel } from "../src/model/labels";
import { buildTrace } from "../src/trace/load";

const fixture = (file: string) => readFileSync(new URL(`../fixtures/${file}`, import.meta.url), "utf8");

test("Go tap UUIDs become R1, R2… in arrival order", () => {
  const text = fixture("go-continuous-c8.jsonl");
  const trace = buildTrace(text);
  const arrivals = text
    .split("\n")
    .filter(Boolean)
    .flatMap((line) => {
      const id = JSON.parse(line).gateway?.arrived?.requestId as string | undefined;
      return id ? [id] : [];
    });
  expect(arrivals.length).toBeGreaterThan(0);
  expect(arrivals.map((id) => requestLabel(trace, id))).toEqual(arrivals.map((_, i) => `R${i + 1}`));
});

test("short recorder ids keep their own names", () => {
  const trace = buildTrace(fixture("continuous-mixed-c8.jsonl"));
  expect(trace.labels.size).toBe(0);
  expect(requestLabel(trace, "R3")).toBe("R3");
});
