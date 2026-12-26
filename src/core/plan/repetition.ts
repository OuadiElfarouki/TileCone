import { flopsOver } from "../metrics";
import { count, fromBox, intersect, isEmpty, type Box, type Region } from "../region";
import type { PlanTotal } from "./interfaces";
import { taskDemand, type TaskRef, type TilePlan } from "./plan";
import type { TileFamily } from "./tile-family";

/** Two tasks one tile apart on `axis`, and a slice of an untiled tensor both compute. */
export type Repetition = { first: TaskRef; second: TaskRef; axis: number; tensorId: string; box: Box };

type MeasuredPlan = { plan: TilePlan; work: PlanTotal };

type Overlap = { family: TileFamily; first: TaskRef; second: TaskRef; axis: number; tensorId: string; shared: Region };

/**
 * The untiled tensors each family's first task computes in common with its
 * neighbour along every axis. Which axis repeats work depends on the operand
 * the untiled tensor is read as, so the neighbour in listing order alone
 * misses half the cases.
 */
function overlapsOf(plan: TilePlan, include?: ReadonlySet<string>): Overlap[] {
  const out: Overlap[] = [];
  for (const family of plan.families.values()) {
    if (family.count < 2 || (include && !include.has(family.tensorId))) continue;
    const at = (axis: number | null): TaskRef => ({
      tensorId: family.tensorId, coord: family.grid.map((_, i) => (i === axis ? 1 : 0)),
    });
    const first = at(null);
    const own = [...taskDemand(plan, first).tensors].filter(([id]) =>
      plan.graph.tensors[id].producer && !plan.families.has(id));
    if (!own.length) continue;
    for (const [axis, tiles] of family.grid.entries()) {
      if (tiles < 2) continue;
      const second = at(axis);
      const other = taskDemand(plan, second).tensors;
      for (const [tensorId, { region }] of own) {
        const theirs = other.get(tensorId)?.region;
        const shared = theirs && intersect(region, theirs);
        if (shared && !isEmpty(shared)) out.push({ family, first, second, axis, tensorId, shared });
      }
    }
  }
  return out;
}

/**
 * A concrete example of work `plan` repeats and `before` does not, or repeats
 * less: never an estimate of the total. The slice worth the most FLOPs is
 * returned; a view computes nothing and is never the example.
 *
 * Require an exact increase for the family and the named intermediate. A
 * finer grid can redistribute the same work across more tasks, e.g. for
 * concat([H, H]), while another intermediate accounts for the increase.
 * An overlap both plans have explains no difference between them, however
 * large, so it is left out. One qualifies when no overlap in `before` computes
 * the tensor twice, or when the same family did and is now cut finer on the
 * axis the pair lies along, and no coarser on any other axis it repeated the
 * tensor along, which could have offset it.
 *
 * Finding none says nothing about the other tasks, about work two different
 * families repeat, or about reduction statistics, which are recomputed without
 * an untiled tensor to name.
 */
export function addedRepetition(
  { plan, work }: MeasuredPlan,
  { plan: before, work: previous }: MeasuredPlan
): Repetition | null {
  const increased = new Set<string>();
  for (const [id, now] of work.recomputedByFamily) {
    if (now.status !== "exact" || now.value <= 0) continue;
    const prior = previous.recomputedByFamily.get(id);
    if (!before.families.has(id) || (prior?.status === "exact" && now.value > prior.value))
      increased.add(id);
  }
  const candidates = overlapsOf(plan, increased).filter(({ shared }) => shared.exact);
  if (!candidates.length) return null;
  const earlier = overlapsOf(before);
  let best: { found: Overlap; flops: number } | null = null;
  for (const found of candidates) {
    const { family, axis, tensorId, shared } = found;
    const now = work.recomputedByTensor.get(family.tensorId)?.get(tensorId);
    const priorFamily = previous.recomputedByTensor.get(family.tensorId);
    const prior = priorFamily?.get(tensorId);
    if (!now || now.status !== "exact" || now.value <= 0) continue;
    if (before.families.has(family.tensorId) &&
      (!priorFamily || (prior && (prior.status !== "exact" || now.value <= prior.value)))) continue;
    const known = earlier.filter((overlap) => overlap.tensorId === tensorId);
    if (known.length) {
      const was = before.families.get(family.tensorId);
      const finer = was && family.grid[axis] > was.grid[axis] && known.every((overlap) =>
        overlap.family.tensorId === family.tensorId && family.grid[overlap.axis] >= was.grid[overlap.axis]);
      if (!finer) continue;
    }
    const { flops } = flopsOver(plan.graph, new Map([[tensorId, { region: shared }]]));
    if (flops.status !== "exact" || !flops.value || (best && flops.value <= best.flops)) continue;
    best = { found, flops: flops.value };
  }
  if (!best) return null;
  const { first, second, axis, tensorId, shared } = best.found;
  // A slice is easier to find on the card than a union: name its largest box.
  let box = shared.boxes[0];
  let size = count(fromBox(box));
  for (const other of shared.boxes) {
    const volume = count(fromBox(other));
    if (volume > size) [box, size] = [other, volume];
  }
  return { first, second, axis, tensorId, box };
}
