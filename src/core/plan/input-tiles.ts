/**
 * The tiles an operation's operands take from the tile of its result.
 *
 * A producer tile that matches what one consumer task reads gives each task as
 * few producers as the operation allows. Per operand axis the extent is how far
 * the demand moves from one task to the next, not how wide it is: a convolution
 * task reads a halo past its own rows, and tiles as wide as the halo would
 * drift out of step with the tasks. An axis whose demand does not move, such as
 * the contracted axis of a `matmul`, takes everything one task reads of it.
 *
 * These are suggestions. Nothing here claims a producer tile is read whole.
 */

import { executeBoundedQuery } from "../executor";
import { producerNode, type ResolvedGraph } from "../graph";
import { type Box, boundingBox, fromBox } from "../region";
import type { TilePlan } from "./plan";
import { type TileFamily, tileBox, tileFamily } from "./tile-family";

/** What the task at `coord` reads of each operand, as one box per tensor. */
function reads(graph: ResolvedGraph, family: TileFamily, inputs: readonly string[], coord: readonly number[]): Map<string, Box> {
  const cone = executeBoundedQuery(graph, {
    tensorId: family.tensorId, region: fromBox(tileBox(family, coord)), direction: "backward", frontier: [...inputs],
  });
  const boxes = new Map<string, Box>();
  for (const id of inputs) {
    const region = cone.tensors.get(id)?.region;
    const box = region && boundingBox(region);
    if (box) boxes.set(id, box);
  }
  return boxes;
}

/** The tile each produced operand of `tensorId`'s operation takes when the
 * tensor is tiled at `tile`. An operand no sampled task reads is left out. */
export function inputTiles(graph: ResolvedGraph, tensorId: string, tile: readonly number[]): Map<string, number[]> {
  const inferred = new Map<string, number[]>();
  const node = producerNode(graph, tensorId);
  const inputs = [...new Set(node?.inputs ?? [])].filter((id) => graph.tensors[id].producer);
  const family = tileFamily(tensorId, graph.tensors[tensorId].resolved, tile);
  if (!inputs.length || family.count === 0) return inferred;
  // Away from the edges first, where padding shortens a read. A `concat` task
  // reads one operand only, so both ends are tried for the others.
  const samples = [
    family.grid.map((n) => Math.min(1, Math.max(0, n - 2))),
    family.grid.map((n) => n - 1),
    family.grid.map(() => 0),
  ];
  for (const at of samples) {
    const missing = inputs.filter((id) => !inferred.has(id));
    if (!missing.length) break;
    const here = reads(graph, family, missing, at);
    if (!here.size) continue;
    const steps = family.grid.flatMap((n, axis) => {
      if (n < 2) return [];
      const next = at.map((c, a) => (a === axis ? (c + 1 < n ? c + 1 : c - 1) : c));
      return [reads(graph, family, missing, next)];
    });
    for (const [id, box] of here) {
      const shape = graph.tensors[id].resolved;
      inferred.set(id, box.map((interval, axis) => {
        // An edge can hold one end of the read still, so the larger move counts;
        // of several result axes that move it, the finest one is the task's.
        const moves = steps.flatMap((step) => {
          const other = step.get(id)?.[axis];
          const move = other ? Math.max(Math.abs(other.lo - interval.lo), Math.abs(other.hi - interval.hi)) : 0;
          return move > 0 ? [move] : [];
        });
        const extent = moves.length ? Math.min(...moves) : interval.hi - interval.lo;
        return Math.max(1, Math.min(extent, shape[axis]));
      }));
    }
  }
  return inferred;
}

const byPlan = new WeakMap<TilePlan, ReadonlyMap<string, readonly number[]>>();

/**
 * The tile every untiled tensor upstream of a plan would take, one operation at
 * a time from the tiled tensors back. A tensor several of them read takes the
 * largest on each axis.
 */
export function inferredTiles(plan: TilePlan): ReadonlyMap<string, readonly number[]> {
  const known = byPlan.get(plan);
  if (known) return known;
  const tiles = new Map<string, readonly number[]>();
  for (const node of [...plan.graph.topo].reverse())
    for (const output of node.outputs) {
      const tile = plan.families.get(output)?.tile ?? tiles.get(output);
      if (!tile) continue;
      for (const [id, wanted] of inputTiles(plan.graph, output, tile)) {
        if (plan.families.has(id)) continue;
        const others = tiles.get(id);
        tiles.set(id, others ? wanted.map((n, axis) => Math.max(n, others[axis])) : wanted);
      }
    }
  byPlan.set(plan, tiles);
  return tiles;
}
