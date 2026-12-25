/**
 * Choosing the chunks of a task's reduction: the fewest steps whose reads stay within a byte
 * limit (SYSTEM.md §Steps). The sweep takes the chunks of every tile extent by this rule, and
 * `fitChunks` applies it to one tensor of a plan at the tile it already has.
 */

import { type Figure, maxFigures } from "../metrics";
import type { BoundedCone } from "../propagate";
import { planLimitsOf, type PlanLimits } from "./limits";
import { type StepSpec, taskDemand, tilePlan, type TilePlan } from "./plan";
import { axisSteps, budgetVerdict, type ReducedAxis, stagingOf, stepOf, stepPayload, stepsPositionFree, taskSteps } from "./steps";
import { range, tiles as tilesOf } from "./tile-family";

/** Powers of two below an extent, and the extent itself. */
export function extentOptions(extent: number): number[] {
  const out: number[] = [];
  for (let e = 1; e < extent; e *= 2) out.push(e);
  out.push(extent);
  return out;
}

/** One item from each list, every combination, in row-major order. Lazy:
 * tile choices grow exponentially with rank, so a work limit can stop the
 * search without allocating the whole space. */
export function* choices<T>(lists: readonly (readonly T[])[]): Generator<T[]> {
  for (const index of range(lists.map(() => 0), lists.map((list) => list.length)))
    yield index.map((i, axis) => lists[axis][i]);
}

const stepsOfChunks = (reduced: readonly ReducedAxis[], chunks: readonly number[]): number =>
  chunks.reduce((n, chunk, i) => n * axisSteps(reduced[i].extent, chunk), 1);

/** Chunks parallel to the reduced axes as a declaration holds them, by axis label, with the
 * axes taken whole left out. */
export const chunksByLabel = (reduced: readonly ReducedAxis[], chunks: readonly number[]): Record<string, number> =>
  Object.fromEntries(reduced.flatMap((axis, i) => (chunks[i] === axis.extent ? [] : [[axis.label, chunks[i]]])));

/** Every chunking of the reduced axes, fewest steps first. Past the cap the
 * smallest chunks of every axis are left out, so the whole axis always stays;
 * `leftOut` is the fewest steps of a chunking left out, null when none is. */
function chunkingsOf(reduced: readonly ReducedAxis[], cap: number): { list: { chunks: number[]; steps: number }[]; leftOut: number | null } {
  const perAxis = reduced.map((axis) => extentOptions(axis.extent).reverse());
  let leftOut: number | null = null;
  while (perAxis.reduce((n, list) => n * list.length, 1) > cap) {
    const longest = perAxis.reduce((best, list, i) => (list.length > perAxis[best].length ? i : best), 0);
    // The fewest steps with this chunk are those with every other axis whole.
    const steps = axisSteps(reduced[longest].extent, perAxis[longest].pop()!);
    leftOut = Math.min(steps, leftOut ?? steps);
  }
  const list = [...choices(perAxis)]
    .map((chunks) => ({ chunks, steps: stepsOfChunks(reduced, chunks) }))
    .sort((a, b) => a.steps - b.steps);
  return { list, leftOut };
}

/** What one chunking measures: its largest step in bytes, that a step is not within the
 * limit, or that finding out would take more work than is allowed. */
export type ChunkMeasure = number | "over" | "cut";

export type ChunkSearch =
  /** `capped`: chosen from a capped list. `fewerUntried`: a chunking it left out has fewer
   * steps, so whether one of those is within the limit is not known. */
  | Readonly<{ status: "fits"; chunks: readonly number[]; steps: number; stepBytes: number; capped: boolean; fewerUntried: boolean }>
  /** No chunking is within the limit, one element per reduced axis included. */
  | Readonly<{ status: "over" }>
  /** Nothing fitted before a chunking that was too much work to measure. `capped`: that was
   * one element per reduced axis, after a capped list, so those left out were not tried. */
  | Readonly<{ status: "cut"; capped: boolean }>
  /** Nothing tried fits, and one element per reduced axis, which the cap left out, does. */
  | Readonly<{ status: "capped" }>;

/**
 * The chunking with the fewest steps that `measure` finds within the limit; among those with
 * as few steps as the first that fits, the smallest payload, then the first tried.
 */
export function searchChunkings(
  reduced: readonly ReducedAxis[],
  cap: number,
  measure: (chunks: readonly number[], steps: number) => ChunkMeasure
): ChunkSearch {
  const { list, leftOut } = chunkingsOf(reduced, cap);
  let best: { chunks: number[]; steps: number; stepBytes: number } | null = null;
  for (const { chunks, steps } of list) {
    if (best && steps > best.steps) break;
    const stepBytes = measure(chunks, steps);
    // Later chunkings have at least as many steps, so none of them can be measured either.
    if (stepBytes === "cut") {
      if (best) break;
      return { status: "cut", capped: false };
    }
    if (stepBytes !== "over" && (!best || stepBytes < best.stepBytes)) best = { chunks, steps, stepBytes };
  }
  if (best) return { status: "fits", ...best, capped: leftOut !== null, fewerUntried: leftOut !== null && leftOut < best.steps };
  if (leftOut === null) return { status: "over" };
  // The smallest payload of all is one element per reduced axis, which the cap may have left
  // out. An empty axis has no element to take one of; it stays whole.
  const ones = reduced.map((axis) => Math.min(1, axis.extent));
  const smallest = measure(ones, stepsOfChunks(reduced, ones));
  if (smallest === "cut") return { status: "cut", capped: true };
  return { status: smallest === "over" ? "over" : "capped" };
}

/** What chunks can do for a tiled tensor whose steps read more than a byte limit. */
export type ChunkFit =
  /** The chunking `searchChunkings` picks, as a declaration that keeps the plan's loop order
   * and accumulator. `bytes` is its largest step over every task. */
  | Readonly<{ status: "fits"; spec: StepSpec; steps: number; bytes: Figure; fewerUntried: boolean }>
  /** None is within the limit: with one element per reduced axis some step still reads `bytes`,
   * the most that any is proven to. */
  | Readonly<{ status: "none"; bytes: Figure }>
  /** None is proven within it. With one element per reduced axis no step is proven over it
   * either: the largest is only known to read `bytes` at most. */
  | Readonly<{ status: "bounded"; bytes: Figure }>
  /** Nothing measured fits, and not every chunking was measured. */
  | Readonly<{ status: "unchecked"; reason: string }>;

/**
 * The chunks that bring a tiled tensor's largest step within `stepBytes` at its present tile,
 * in the fewest steps. Every step of every task is measured, or the one that is the largest
 * where position cannot matter, so a chunking returned here is within the limit and not only
 * likely to be. One whose largest step `familyPayload` would then decline to measure is not
 * returned: declaring it would trade a figure over the limit for no figure. Null where the
 * tensor has no reduction to chunk.
 */
export function fitChunks(plan: TilePlan, tensorId: string, stepBytes: number, options: { limits?: PlanLimits } = {}): ChunkFit | null {
  const limits = planLimitsOf(options);
  const staging = stagingOf(plan, tensorId);
  if (!staging.staged) return null;
  const { reduced } = staging;
  const family = plan.families.get(tensorId)!;
  const positionFree = stepsPositionFree(plan, staging);
  const tiles = Object.fromEntries([...plan.families].map(([id, { tile }]) => [id, [...tile]]));
  const { chunk: _replaced, ...kept } = plan.steps.get(tensorId) ?? {};
  const specOf = (chunks: readonly number[]): StepSpec => ({ ...kept, chunk: chunksByLabel(reduced, chunks) });

  // A task's demand does not depend on its chunks, so each task's is found once.
  const cones: BoundedCone[] = [];
  const measured = new Map<readonly number[], Figure>();
  // One axis's chunkings halve in steps from the finest, each count rounded up, and so come to
  // under three times its own; the bound is for several axes, which have many of as many steps.
  let left = 3 * limits.payloadEvaluations;
  let reason = "";
  let finestSteps: Figure[] = [];

  const measure = (chunks: readonly number[], steps: number): ChunkMeasure => {
    // A plan cannot declare more steps than a safe integer counts (`PLAN_STEPS`).
    if (!Number.isSafeInteger(steps)) {
      reason = "the rest take more steps than a plan can declare";
      return "cut";
    }
    reason = `the next would take ${family.count} task${family.count === 1 ? "" : "s"} of ${steps} step${steps === 1 ? "" : "s"} to measure`;
    if (!positionFree && family.count * steps > limits.payloadEvaluations) return "cut";
    // A chunking is left at its first step not within the limit. The finest is measured to the
    // end: when it fails too, its largest step is what the caller reports.
    const finest = chunks.every((chunk) => chunk <= 1);
    const chunked = tilePlan(plan.graph, tiles, { [tensorId]: specOf(chunks) });
    const figures: Figure[] = [];
    let nth = 0;
    for (const coord of tilesOf(family)) {
      const task = { tensorId, coord };
      const divided = taskSteps(chunked, task, (cones[nth] ??= taskDemand(plan, task)));
      if (!("staging" in divided)) throw new Error(`"${tensorId}" lost its steps under a chunking`);
      for (let index = 0; index < (positionFree ? 1 : steps); index++) {
        if (left-- <= 0) return "cut";
        const { bytes } = stepPayload(chunked, stepOf(chunked, divided, index));
        if (!finest && budgetVerdict(bytes, stepBytes) !== "within") return "over";
        figures.push(bytes);
      }
      if (positionFree) break; // the first task's first step is the family's largest
      nth++;
    }
    if (figures.some((bytes) => budgetVerdict(bytes, stepBytes) !== "within")) {
      finestSteps = figures;
      return "over";
    }
    const largest = maxFigures(figures);
    measured.set(chunks, largest);
    return largest.value!;
  };

  const found = searchChunkings(reduced, limits.sweepChunkings, measure);
  if (found.status === "fits")
    return { status: "fits", spec: specOf(found.chunks), steps: found.steps, bytes: measured.get(found.chunks)!, fewerUntried: found.fewerUntried };
  if (found.status === "capped" || (found.status === "cut" && found.capped))
    return { status: "unchecked", reason: "there are more of them than are tried" };
  if (found.status === "cut") return { status: "unchecked", reason };
  // A step over the limit at one element per reduced axis is contained in a step of every other
  // chunking, which reads at least as much - where its figure is a size and not a bound.
  const proven = finestSteps.filter((bytes) => budgetVerdict(bytes, stepBytes) === "over");
  return proven.length
    ? { status: "none", bytes: maxFigures(proven) }
    : { status: "bounded", bytes: maxFigures(finestSteps) };
}
