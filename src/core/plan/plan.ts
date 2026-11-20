/**
 * A tile plan: which produced tensors are divided into tasks, and how.
 *
 * Each declared family writes one complete tensor, one tile per task. By
 * default its tasks read other tiled tensors and graph inputs, computing the
 * untiled intermediates themselves. A consuming family can instead declare
 * tiled intermediates to recompute: their materialized families remain, but
 * this consumer's demand passes through them. Each producer task uses its own
 * family's policy, independent of the consumer that needs it.
 *
 * A plan keeps the graph it was checked against, so every query on it runs
 * against that graph.
 */

import { executeBoundedQuery } from "../executor";
import { nodeById, type ResolvedGraph } from "../graph";
import type { BoundedCone } from "../propagate";
import { fromBox, type Region } from "../region";
import type { DType } from "../dtypes";
import { isTile, PlanError, tileBox, TileFamily, tileFamily } from "./tile-family";

/**
 * How the tasks of one tiled tensor divide their reduction (`steps.ts`). Every
 * field is optional, and a tensor with none computes each tile's reduction in
 * one step.
 */
export type StepSpec = Readonly<{
  /** Chunk extent per reduced loop axis, by the axis's label. An axis left out
   * is taken whole. */
  chunk?: Readonly<Record<string, number>>;
  /** The reduced axes, outermost loop first. Left out: the order the operation
   * declares them in. */
  order?: readonly string[];
  /** The dtype the running sum is held in. Left out: `f32` for a
   * floating-point result, the result's own dtype otherwise. */
  accumulator?: DType;
}>;

export type TilePlan = {
  readonly graph: ResolvedGraph;
  /** One family per planned tensor, in tensor-id order. */
  readonly families: ReadonlyMap<string, TileFamily>;
  /** Tiled tensors recomputed inside each consuming family's tasks. Only
   * nonempty declarations are stored; each set is in tensor-id order. */
  readonly recompute: ReadonlyMap<string, ReadonlySet<string>>;
  /** Each consuming family's read boundary, sorted. Default families share
   * one array rather than allocating a quadratic number of entries. */
  readonly frontiers: ReadonlyMap<string, readonly string[]>;
  /** Step declarations per tiled tensor. `stagingOf` in `steps.ts` checks one
   * against the graph when it is first used; `checkSteps` checks them all. */
  readonly steps: ReadonlyMap<string, StepSpec>;
};

/** A task: tile `coord` of the family planned for `tensorId`. */
export type TaskRef = { readonly tensorId: string; readonly coord: readonly number[] };

/**
 * Check a plan against a graph. `tiles` maps each planned tensor to its tile
 * extents. Only produced tensors can be planned: a graph input has no task
 * that computes it. `recompute` maps a consuming family to tiled intermediates
 * its tasks compute instead of reading. This changes neither family's tiling
 * nor removes any declared producer tasks or writes.
 */
export function tilePlan(
  graph: ResolvedGraph,
  tiles: Readonly<Record<string, readonly number[]>>,
  steps: Readonly<Record<string, StepSpec>> = {},
  recompute: Readonly<Record<string, readonly string[]>> = {}
): TilePlan {
  const families = new Map<string, TileFamily>();
  for (const tensorId of Object.keys(tiles).sort()) {
    const tensor = graph.tensors[tensorId];
    if (!tensor) throw new PlanError("PLAN_UNKNOWN_TENSOR", `unknown tensor "${tensorId}"`);
    if (!tensor.producer)
      throw new PlanError(
        "PLAN_GRAPH_INPUT",
        `"${tensorId}" is a graph input; no task produces it, so it has no tiles to plan`
      );
    families.set(tensorId, tileFamily(tensorId, tensor.resolved, tiles[tensorId]));
  }
  const frontier = Object.freeze(Object.values(graph.tensors)
    .filter((t) => !t.producer || families.has(t.id))
    .map((t) => t.id)
    .sort());
  const policies = new Map<string, ReadonlySet<string>>();
  const frontiers = new Map<string, readonly string[]>([...families.keys()].map((id) => [id, frontier]));
  for (const consumer of Object.keys(recompute).sort()) {
    if (!families.has(consumer))
      throw new PlanError("PLAN_UNPLANNED", `recomputation is declared for "${consumer}", which the plan does not tile`);
    const targets = recompute[consumer];
    if (!Array.isArray(targets))
      throw new PlanError("PLAN_POLICY", `recomputation for "${consumer}" must list tiled tensors`);
    const bypass = new Set<string>();
    for (const target of targets) {
      if (typeof target !== "string" || !families.has(target) || target === consumer || bypass.has(target))
        throw new PlanError("PLAN_POLICY", `"${consumer}" must recompute distinct other tiled tensors; invalid target "${String(target)}"`);
      bypass.add(target);
    }
    if (!bypass.size) continue;
    const boundary = Object.freeze(frontier.filter((id) => !bypass.has(id)));
    const stops = new Set(boundary);
    const seen = new Set<string>();
    const reached = new Set<string>();
    // Check structural reachability after applying all bypasses together.
    // A target hidden behind a retained materialization has no effect, while
    // empty output regions must not invalidate an otherwise meaningful policy.
    const queue = [consumer];
    while (queue.length) {
      const id = queue.pop()!;
      if (seen.has(id)) continue;
      seen.add(id);
      if (bypass.has(id)) reached.add(id);
      if (id !== consumer && stops.has(id)) continue;
      const producer = graph.tensors[id].producer;
      if (producer) queue.push(...nodeById(graph, producer.nodeId)!.inputs);
    }
    for (const target of bypass)
      if (!reached.has(target))
        throw new PlanError("PLAN_POLICY", `"${target}" is not reachable inside tasks of "${consumer}"; another materialized tensor may stop the demand`);
    policies.set(consumer, new Set([...bypass].sort()));
    frontiers.set(consumer, boundary);
  }
  const declared = new Map<string, StepSpec>();
  for (const tensorId of Object.keys(steps).sort()) {
    if (!families.has(tensorId))
      throw new PlanError(
        "PLAN_UNPLANNED",
        `steps are declared for "${tensorId}", which the plan does not tile`
      );
    declared.set(tensorId, steps[tensorId]);
  }
  return { graph, families, recompute: policies, frontiers, steps: declared };
}

/** The read boundary of one consuming family. A producer reached across this
 * boundary uses its own family's boundary when its tasks are inspected. */
export function frontierOf(plan: TilePlan, tensorId: string): readonly string[] {
  const frontier = plan.frontiers.get(tensorId);
  if (!frontier) throw new PlanError("PLAN_UNPLANNED", `the plan does not tile "${tensorId}"`);
  return frontier;
}

/** The family a task belongs to, after checking that the task names one of its tiles. */
export function familyOf(plan: TilePlan, task: TaskRef): TileFamily {
  const family = plan.families.get(task.tensorId);
  if (!family) throw new PlanError("PLAN_UNPLANNED", `the plan does not tile "${task.tensorId}"`);
  if (!isTile(family, task.coord))
    throw new PlanError(
      "PLAN_TASK",
      `"${task.tensorId}" has no tile [${task.coord.join(", ")}]; its grid is [${family.grid.join(", ")}]`
    );
  return family;
}

/**
 * What one task reads and computes: the bounded cone from its tile, stopped at
 * the plan's frontier. `crossings` gives what it reads per operand slot, so a
 * tensor read through two slots appears twice; the cone's other produced
 * tensors are the untiled intermediates the task computes itself.
 */
export function taskDemand(plan: TilePlan, task: TaskRef): BoundedCone {
  const family = familyOf(plan, task);
  return regionDemand(plan, task.tensorId, fromBox(tileBox(family, task.coord)));
}

/**
 * The bounded cone of any region of a tiled tensor at the plan's frontier.
 * Over a union of tiles it is the union of those tasks' demand, since a cone
 * relates each element on its own.
 */
export function regionDemand(plan: TilePlan, tensorId: string, region: Region): BoundedCone {
  return executeBoundedQuery(plan.graph, { tensorId, region, direction: "backward", frontier: frontierOf(plan, tensorId) });
}
