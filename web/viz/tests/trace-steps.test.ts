import { expect, test } from 'vitest'
import { FinishReason } from '../src/gen/inference'
import { groupSteps } from '../src/trace/group'
import { parseTrace, parseTraceLine } from '../src/trace/parse'

const header = {
  version: 1, policy: 'static', source: 'recorder-py',
  nSlots: 1, perSeqCtx: 64, nBatch: 64, model: 'fixture', workload: 'one request',
}
const headerLine = JSON.stringify({ header })

test('decode recorder timestamps, omitted proto defaults, and a named finish reason', () => {
  const { events } = parseTrace([
    headerLine,
    '{"tUs":"0","gateway":{"arrived":{"requestId":"r","maxTokens":16}}}',
    '{"tUs":"42","engine":{"admitted":{"requestId":"r"}}}',
    '{"engine":{"finished":{"requestId":"r","reason":"FINISH_REASON_EOS"}}}',
    '{"engine":{"stats":{"step":"1","freeSlots":1}}}',
  ].join('\r\n') + '\r\n')

  expect(events[0]).toEqual({ kind: 'arrival', requestId: 'r', maxTokens: 16, tUs: 0 })
  expect(events[1]).toMatchObject({ kind: 'engine', tUs: 42, payload: { admitted: { slotId: 0 } } })
  expect(events[2]).toMatchObject({
    payload: { finished: { reason: FinishReason.FINISH_REASON_EOS, tokensGenerated: 0 } },
  })
  expect(events[3]).toMatchObject({ payload: { stats: { step: 1, prefillTokens: 0, kvUsed: 0 } } })
})

test('each stats event closes the group that contains it; a trailing reject remains visible', () => {
  const { events } = parseTrace([
    headerLine,
    '{"gateway":{"arrived":{"requestId":"r","maxTokens":16}}}',
    '{"engine":{"stats":{"step":"1"}}}',
    '{"engine":{"stats":{"step":"2"}}}',
    '{"engine":{"rejected":{"requestId":"r","reason":"cancelled before admission"}}}',
  ].join('\n'))
  const groups = groupSteps(events)
  expect(groups.map(group => group.events)).toEqual([[events[0], events[1]], [events[2]], [events[3]]])
  expect(groups.map(group => group.stats?.step)).toEqual([1, 2, undefined])
  expect(groupSteps(events.slice(0, 3))).toHaveLength(2)
  expect(groupSteps(parseTrace(headerLine).events)).toEqual([])
})

test.each([
  ['{"gateway":{"arrived":{"requestID":"r","maxTokens":16}}}', 'gateway.arrived.requestId'],
  ['{"engine":{"stats":{},"finished":{}}}', 'one engine payload'],
  ['{"engine":{"admitted":{"requestId":"r","slotId":"bad"}}}', 'engine.admitted.slotId'],
  ['{"engine":{"token":{"requestId":"r","index":-1}}}', 'engine.token.index'],
  ['{"engine":{"finished":{"requestId":"r","tokensGenerated":true}}}', 'engine.finished.tokensGenerated'],
  ['{"engine":{"unknown":{}}}', 'unknown engine payload'],
  ['{"engine":{"stats":{"step":"9007199254740993"}}}', 'engine.stats.step'],
  ['{"tUs":"9007199254740993","engine":{"stats":{}}}', 'tUs'],
  ['{"gateway":{"arrived":{"requestId":"r","maxTokens":2147483648}}}', 'gateway.arrived.maxTokens'],
])('reject malformed input with its JSONL line number: %s', (line, field) => {
  expect(() => parseTrace(headerLine + '\n' + line)).toThrow('Trace line 2')
  expect(() => parseTraceLine(line)).toThrow(field)
})

test('require one versioned header at the beginning of the trace', () => {
  expect(() => parseTrace('')).toThrow('missing trace header')
  expect(() => parseTrace('{"engine":{"stats":{}}}')).toThrow('header before the first event')
  expect(() => parseTrace(headerLine + '\n' + headerLine)).toThrow('unexpected second header')
  expect(() => parseTraceLine(JSON.stringify({ header: { ...header, version: 2 } }))).toThrow('version')
})
