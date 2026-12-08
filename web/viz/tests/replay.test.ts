import { readFileSync, readdirSync } from "node:fs";
import { expect, test } from "vitest";
import { assertStepInvariants } from "../src/model/invariants";
import { applyStep } from "../src/model/reduce";
import { createInitialState } from "../src/model/state";
import { createTimeline } from "../src/model/timeline";
import { groupSteps } from "../src/trace/group";
import { parseTrace } from "../src/trace/parse";

const fixtureDirectory = new URL("../fixtures/", import.meta.url);
const edgeDirectory = new URL("../fixtures/edges/", import.meta.url);
const catalogUrl = new URL("../public/traces/index.json", import.meta.url);
const catalog: { policy: string; file: string }[] = JSON.parse(
  readFileSync(catalogUrl, "utf8"),
);

const traceUrls = [
  ...["continuous-mixed-c8.jsonl", "static-mixed-c8.jsonl"].map(
    file => new URL(file, fixtureDirectory),
  ),
  ...readdirSync(edgeDirectory)
    .filter(file => file.endsWith(".jsonl"))
    .map(file => new URL(file, edgeDirectory)),
  ...catalog.map(entry => new URL(entry.file, catalogUrl)),
];

test.each(traceUrls.map(url => [url] as const))(
  "replays every step and preserves its stats: %s",
  url => {
    const { header, events } = parseTrace(readFileSync(url, "utf8"));
    const groups = groupSteps(events);
    let state = createInitialState(header.nSlots);

    for (const group of groups) {
      state = applyStep(state, group);
      assertStepInvariants(state, group);
    }
  },
);

test.each(catalog.map(entry => [entry] as const))(
  "seeking through the %s public trace matches sequential replay",
  entry => {
    const { header, events } = parseTrace(
      readFileSync(new URL(entry.file, catalogUrl), "utf8"),
    );
    const groups = groupSteps(events);
    const timeline = createTimeline(groups, header.nSlots);
    let sequential = createInitialState(header.nSlots);

    expect(timeline.seek(0)).toEqual(sequential);
    for (let index = 0; index < groups.length; index += 1) {
      sequential = applyStep(sequential, groups[index]);
      expect(timeline.seek(index + 1)).toEqual(sequential);
    }
  },
);
