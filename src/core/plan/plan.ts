/**
 * A tile plan: which produced tensors are divided into tasks, and how (SYSTEM.md
 * section 8b). A task's demand is the bounded cone from its tile, stopped at
 * every tiled tensor and graph input; an untiled intermediate is recomputed by
 * each task that needs it. A plan keeps the graph it was checked against.
 */

import { executeBoundedQuery } from "../executor";
import type { ResolvedGraph } from "../graph";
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
  /** Where every task stops: the tiled tensors and the graph inputs, sorted. */
  readonly frontier: readonly string[];
  /** Step declarations per tiled tensor. `stagingOf` in `steps.ts` checks one
   * against the graph when it is first used; `checkSteps` checks them all. */
  readonly steps: ReadonlyMap<string, StepSpec>;
};

/** A task: tile `coord` of the family planned for `tensorId`. */
export type TaskRef = { readonly tensorId: string; readonly coord: readonly number[] };

/**
 * Check a plan against a graph. `tiles` maps each planned tensor to its tile
 * extents. Only produced tensors can be planned: a graph input has no task
 * that computes it.
 */
export function tilePlan(
  graph: ResolvedGraph,
  tiles: Readonly<Record<string, readonly number[]>>,
  steps: Readonly<Record<string, StepSpec>> = {}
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
  const frontier = Object.values(graph.tensors)
    .filter((t) => !t.producer || families.has(t.id))
    .map((t) => t.id)
    .sort();
  const declared = new Map<string, StepSpec>();
  for (const tensorId of Object.keys(steps).sort()) {
    if (!families.has(tensorId))
      throw new PlanError(
        "PLAN_UNPLANNED",
        `steps are declared for "${tensorId}", which the plan does not tile`
      );
    declared.set(tensorId, steps[tensorId]);
  }
  return { graph, families, frontier, steps: declared };
}

/**
 * Why `tile` cannot tile `tensorId` on its own, or null when it can: the
 * tensor must exist and be computed, the tile must match its rank with
 * positive integer extents, and the task count must be a safe integer. Only a
 * `PlanError` is a reason; anything else thrown is a fault and propagates.
 */
export function checkTile(graph: ResolvedGraph, tensorId: string, tile: readonly number[]): PlanError | null {
  try {
    tilePlan(graph, { [tensorId]: tile });
    return null;
  } catch (e) {
    if (e instanceof PlanError) return e;
    throw e;
  }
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
  return executeBoundedQuery(plan.graph, { tensorId, region, direction: "backward", frontier: plan.frontier });
}

/**
 * The tensors a task reads, in operand order: the task's own operation's slots
 * first, `arg0` before `arg1`, then what fused operations further upstream read,
 * nearest first. A tensor read through several slots takes its earliest.
 */
export function readOrder(
  demand: readonly { tensorId: string; node: string; slot: number }[],
  ownNode: string,
  topo: readonly { id: string }[]
): string[] {
  const position = new Map(topo.map((node, i) => [node.id, i]));
  const rank = (d: { node: string; slot: number }): [number, number, number] =>
    d.node === ownNode ? [0, 0, d.slot] : [1, -(position.get(d.node) ?? 0), d.slot];
  const best = new Map<string, [number, number, number]>();
  for (const d of demand) {
    const r = rank(d);
    const prior = best.get(d.tensorId);
    if (!prior || r[0] < prior[0] || (r[0] === prior[0] && (r[1] < prior[1] || (r[1] === prior[1] && r[2] < prior[2]))))
      best.set(d.tensorId, r);
  }
  return [...best].sort(([, a], [, b]) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]).map(([id]) => id);
}
