import type { ReplayEvent, StepGroup } from './schema'

export function groupSteps(events: readonly ReplayEvent[]): StepGroup[] {
  const groups: StepGroup[] = []
  let step: ReplayEvent[] = []

  for (const event of events) {
    step.push(event)
    if (event.kind === 'engine' && event.payload.$case === 'stats') {
      groups.push({ events: step, stats: event.payload.stats })
      step = []
    }
  }

  if (step.length > 0) groups.push({ events: step })
  return groups
}
