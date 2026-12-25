import { intersectBoxes, type Box } from "../region";
import { taskDemand, type TaskRef, type TilePlan } from "./plan";
import { tiles } from "./tile-family";

export type Repetition = { first: TaskRef; second: TaskRef; tensorId: string; box: Box };

/**
 * Look for a concrete example, never an estimate of total repetition. Limit
 * the search to two adjacent tasks and one box per intermediate. Missing a
 * witness says nothing about the other tasks, boxes or reduction statistics.
 */
export function repeatedComputation(plan: TilePlan): Repetition | null {
  const family = [...plan.families.values()].find((f) => f.count >= 2);
  if (!family) return null;
  const coords = tiles(family);
  const first = { tensorId: family.tensorId, coord: coords.next().value! };
  const second = { tensorId: family.tensorId, coord: coords.next().value! };
  const a = taskDemand(plan, first).tensors;
  const b = taskDemand(plan, second).tensors;
  for (const [tensorId, { region }] of a) {
    if (!plan.graph.tensors[tensorId].producer || plan.families.has(tensorId)) continue;
    const other = b.get(tensorId)?.region;
    if (!region.exact || !other?.exact || !region.boxes.length || !other.boxes.length) continue;
    const box = intersectBoxes(region.boxes[0], other.boxes[0]);
    if (box) return { first, second, tensorId, box };
  }
  return null;
}
