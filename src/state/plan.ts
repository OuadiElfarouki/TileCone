/** Plan derivation shared by the plan actions and graph loading. */

import { producerNode, ResolvedGraph } from "../core/graph";
import { PlanReport, taskSupplyOf } from "../core/plan/interfaces";
import { checkTile, StepSpec, TaskRef, TilePlan, tilePlan } from "../core/plan/plan";
import type { Budget } from "../core/plan/sweep";
import { inputTiles } from "../core/plan/input-tiles";
import { replayDepthLimit } from "../core/plan/replay";
import { canonicalSteps } from "../core/plan/steps";
import { isTile, PlanError } from "../core/plan/tile-family";
import { defaultPlanTile } from "../view/tensor/seeds";
import { idRecord, operationForTensor } from "../view/workspace";
import { recordWorkspace, sameNumbers, sameSteps, sameTask, sameTiles } from "./history";
import { KeptPlan, State } from "./types";

/**
 * How many plans can be kept for comparison. Two kept and the current one make
 * three columns, which is what the inspector's width holds legibly.
 */
export const MAX_KEPT_PLANS = 2;

/** Plans of up to this many tasks in all are evaluated whenever the plan
 * changes; larger ones on request (`evaluatePlan`). */
export const AUTO_PLAN_TASKS = 256;

/** The depth a replay of the inspected task's family follows - the one chosen
 * for that family, at most the plan's (`replayDepthLimit`) - and that limit. */
export function replayDepthOf(state: Pick<State, "plan" | "planTask" | "replayDepth">): { depth: number; limit: number } {
  const { plan, planTask: task } = state;
  if (!plan || !task) return { depth: 1, limit: 1 };
  const limit = replayDepthLimit(plan, task.tensorId);
  return { depth: Math.min(state.replayDepth[task.tensorId] ?? 1, limit), limit };
}

/** Tasks across every family of a plan. */
export const planTaskCount = (plan: TilePlan): number =>
  [...plan.families.values()].reduce((n, family) => n + family.count, 0);

/* What the engineer states for the Plan view - the budget and the rates - is
   checked here, where a field edit or a restored link hands it to the store.
   The core functions that read them check their own inputs as well and throw
   a coded PlanError; these say whether a statement is one to keep. */

/** A stated budget: a step bound of at least one byte and, when present, an
 * accumulator bound of at least one byte, both finite; nothing else present.
 * An absent accumulator bound is none. */
export function isBudget(value: unknown): value is Budget {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const bytes = (n: unknown) => typeof n === "number" && Number.isFinite(n) && n >= 1;
  const budget = value as Record<string, unknown>;
  return (
    bytes(budget.stepBytes) &&
    Object.entries(budget).every(([key, field]) =>
      key === "stepBytes" ? true : key === "accumulatorBytes" ? field === undefined || bytes(field) : false
    )
  );
}

export const sameBudget = (a: Budget, b: Budget): boolean =>
  a.stepBytes === b.stepBytes && a.accumulatorBytes === b.accumulatorBytes;

/**
 * The rates the engineer states for the time bound, plus how many SMs the
 * compute rate is spread over. The SM count turns the machine's compute rate
 * into the rate of one task, which runs on one SM; absent, it is the first
 * machine preset's.
 */
export type StatedRates = Readonly<{ flopsPerSecond?: number; bytesPerSecond?: number; sms?: number }>;

/** Stated rates: each rate present is a finite, positive number, an SM count
 * present is a positive whole number, and nothing else is present. */
export function isRates(value: unknown): value is StatedRates {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const positive = (n: unknown) => typeof n === "number" && Number.isFinite(n) && n > 0;
  const count = (n: unknown) => typeof n === "number" && Number.isSafeInteger(n) && n > 0;
  return Object.entries(value).every(([key, field]) =>
    key === "flopsPerSecond" || key === "bytesPerSecond" ? field === undefined || positive(field)
    : key === "sms" ? field === undefined || count(field)
    : false
  );
}

/** The rates with absent ones left out, so two statements of the same rates
 * compare and serialize alike. */
export const presentRates = (rates: StatedRates): StatedRates => ({
  ...(rates.flopsPerSecond === undefined ? {} : { flopsPerSecond: rates.flopsPerSecond }),
  ...(rates.bytesPerSecond === undefined ? {} : { bytesPerSecond: rates.bytesPerSecond }),
  ...(rates.sms === undefined ? {} : { sms: rates.sms }),
});

export const sameRates = (a: StatedRates, b: StatedRates): boolean =>
  a.flopsPerSecond === b.flopsPerSecond && a.bytesPerSecond === b.bytesPerSecond && a.sms === b.sms;

export const NO_PLAN = {
  planTiles: idRecord<number[]>(),
  planSteps: idRecord<StepSpec>(),
  planTask: null,
  plan: null,
  planSupply: null,
} as const;

/**
 * The stored trail, while it still leads to the inspected task and every task
 * on it is still a task of the plan; null otherwise.
 *
 * "Leads to" is identity, not equal coordinates: `to` is the task object the
 * follow step installed. Reaching the same coordinates any other way - a click,
 * an arrow step - installs another object, so a trail left behind can never
 * come back by landing on its task again. An undo restores the object itself,
 * and with it the trail that reached it.
 */
export function activePlanTrail(
  state: Pick<State, "planTrail" | "planTask" | "plan">
): { from: TaskRef[]; to: TaskRef } | null {
  const { planTrail: trail, planTask, plan } = state;
  if (!trail || !plan || !planTask || trail.to !== planTask) return null;
  const valid = trail.from.every((task) => {
    const family = plan.families.get(task.tensorId);
    return !!family && isTile(family, task.coord);
  });
  return valid ? trail : null;
}

/** One tensor's step declaration as the store holds it, empty when it only
 * spells out the defaults, or null when this tiling does not support it. */
export function checkedSteps(
  resolved: ResolvedGraph, tiles: Record<string, number[]>, tensorId: string, spec: StepSpec
): Record<string, StepSpec> | null {
  try {
    return canonicalSteps(tilePlan(resolved, tiles, { [tensorId]: spec }));
  } catch (e) {
    if (!(e instanceof PlanError)) throw e;
    return null;
  }
}

/**
 * The checked plan and the inspected task's supply for one graph.
 *
 * Every stored entry was checked when it was set, against the graph it is
 * stored beside. Entries are still checked one at a time here, so an entry the
 * graph cannot support is dropped instead of failing the whole plan, and a task
 * that no longer names a tile is cleared.
 */
export function derivePlan(
  resolved: ResolvedGraph | null,
  tiles: Record<string, number[]>,
  task: TaskRef | null,
  previous?: Pick<State, "plan" | "planTiles" | "planSteps">,
  steps: Record<string, StepSpec> = previous?.planSteps ?? NO_PLAN.planSteps
): Pick<State, "planTiles" | "planSteps" | "planTask" | "plan" | "planSupply"> {
  if (!resolved) return NO_PLAN;
  /* A plan that divides the same tensors of the same graph at the same extents
   * is the same plan, and the panel holds it by identity: the family report,
   * the producer/consumer matrix and a report someone asked for by hand are all
   * memoized on it. Rebuilding it for an edit that did not change any tiling -
   * stepping the inspected task, most of all - discarded every one of those and
   * recomputed a family-wide analysis per arrow press.
   *
   * The comparison is against the stored tiling, which was validated when it
   * was stored, so equal tilings on one graph validate identically and the
   * checks below can be skipped with them. */
  if (
    previous?.plan &&
    previous.plan.graph === resolved &&
    sameTiles(previous.planTiles, tiles) &&
    sameSteps(previous.planSteps, steps)
  ) {
    const family = task ? previous.plan.families.get(task.tensorId) : undefined;
    const kept = task && family && isTile(family, task.coord) ? task : null;
    return {
      planTiles: previous.planTiles,
      planSteps: previous.planSteps,
      planTask: kept,
      plan: previous.plan,
      planSupply: kept ? taskSupplyOf(previous.plan, kept) : null,
    };
  }
  const valid = Object.create(null) as Record<string, number[]>;
  // A tile not plannable on this graph is dropped.
  for (const [tensorId, tile] of Object.entries(tiles)) if (!checkTile(resolved, tensorId, tile)) valid[tensorId] = tile;
  if (!Object.keys(valid).length) return NO_PLAN;
  /* A step declaration names the loop axes of the contraction its tensor's
     tasks perform, and which contraction that is depends on the tiling: fusing
     an intermediate, or untiling the tensor, can leave a declaration naming
     nothing. Such a declaration is dropped rather than refusing the tile edit
     that outdated it, as an invalid tile is dropped above. */
  const fitting = idRecord<StepSpec>();
  for (const [tensorId, spec] of Object.entries(steps)) {
    if (valid[tensorId]) Object.assign(fitting, checkedSteps(resolved, valid, tensorId, spec));
  }
  // Keep the object the caller holds when nothing was dropped, so an unchanged
  // declaration is the same value to anything comparing by identity.
  const planSteps =
    previous && sameSteps(previous.planSteps, fitting) ? previous.planSteps
    : sameSteps(steps, fitting) ? steps
    : fitting;
  const plan = tilePlan(resolved, valid, planSteps);
  const family = task ? plan.families.get(task.tensorId) : undefined;
  const kept = task && family && isTile(family, task.coord) ? task : null;
  return { planTiles: valid, planSteps, planTask: kept, plan, planSupply: kept ? taskSupplyOf(plan, kept) : null };
}

/** Step choices change payloads even when the whole-plan totals agree. Both
 * declarations are canonical (`canonicalSteps`), as the store holds them. */
export function samePlanConfiguration(
  tilesA: Record<string, number[]>, stepsA: Record<string, StepSpec> | undefined,
  tilesB: Record<string, number[]>, stepsB: Record<string, StepSpec> | undefined
): boolean {
  return sameTiles(tilesA, tilesB) && sameSteps(stepsA ?? {}, stepsB ?? {});
}

export function restoredKeptPlans(
  resolved: ResolvedGraph,
  tilings: readonly Record<string, number[]>[],
  reports: readonly PlanReport[],
  declared: readonly Record<string, StepSpec>[] = []
): KeptPlan[] {
  validateKeptTilings(tilings, declared);
  const plans: KeptPlan[] = [];
  tilings.forEach((tiles, i) => {
    const { total, unwritten } = reports[i];
    if (!total) throw new Error("a kept tiling has no whole-plan figures on this graph");
    const steps = canonicalSteps(tilePlan(resolved, tiles, declared[i]));
    // A workspace saved before declarations were canonical can hold one plan
    // under two spellings. That is no reason to refuse it: the first is kept.
    if (plans.some((plan) => samePlanConfiguration(plan.tiles, plan.steps, tiles, steps))) return;
    plans.push({ id: plans.length + 1, tiles: idRecord(tiles), steps, total, unwritten });
  });
  return plans;
}

/** Check count, alignment and duplicate configurations before evaluation. */
export function validateKeptTilings(
  tilings: readonly Record<string, number[]>[], steps: readonly Record<string, StepSpec>[] = []
): void {
  if (tilings.length > MAX_KEPT_PLANS) throw new Error(`at most ${MAX_KEPT_PLANS} plans are kept`);
  if (steps.length && steps.length !== tilings.length) throw new Error("kept steps must match kept tilings");
  tilings.forEach((tiles, i) => {
    if (tilings.slice(0, i).some((earlier, j) => samePlanConfiguration(earlier, steps[j], tiles, steps[i])))
      throw new Error("a kept plan is listed twice");
  });
}

/**
 * Tiling a consumer also tiles the produced tensors it reads.
 *
 * An untiled tensor is computed inside every task that reads it, so tiling the
 * consumer alone would open on a task that recomputes its whole upstream graph
 * and names no producer. Starting from one operation per task shows the
 * interface the view is for; clearing an operand's tiling is then what fuses
 * it. The extents are what one consumer task reads of each operand
 * (`inputTiles`), and can be changed or removed like any other.
 */
export function withProducedInputs(
  state: Pick<State, "resolved" | "gridTile" | "axisTiles" | "viewCfgs">,
  tiles: Record<string, number[]>,
  tensorId: string
): Record<string, number[]> {
  const resolved = state.resolved!;
  const node = producerNode(resolved, tensorId);
  if (!node) return tiles;
  const next = { ...tiles };
  const inferred = inputTiles(resolved, tensorId, tiles[tensorId]);
  for (const input of node.inputs)
    if (resolved.tensors[input]?.producer && !next[input]) {
      const own = state.viewCfgs[input]?.tile;
      next[input] = (own ? undefined : inferred.get(input)) ?? defaultPlanTile(resolved, input, state, state.viewCfgs);
    }
  return next;
}

/**
 * Retile what followed a tensor's old tile, upstream through the plan.
 *
 * An operand still at the extents its consumer's tile gave it is following that
 * tile, and moves with it. One at any other extents was chosen, and stays. The
 * comparison needs no record of which is which, so links and undo carry nothing
 * extra. Changes `tiles` in place.
 */
function retileFollowers(
  state: Pick<State, "resolved" | "viewCfgs">, tiles: Record<string, number[]>, tensorId: string, before: readonly number[]
): void {
  const resolved = state.resolved!;
  const old = inputTiles(resolved, tensorId, before);
  for (const [input, wanted] of inputTiles(resolved, tensorId, tiles[tensorId])) {
    const current = tiles[input];
    const followed = old.get(input);
    if (!current || !followed || state.viewCfgs[input]?.tile) continue;
    if (!sameNumbers(current, followed) || sameNumbers(current, wanted) || checkTile(resolved, input, wanted)) continue;
    tiles[input] = wanted;
    retileFollowers(state, tiles, input, current);
  }
}

/** The tiling after `tensorId` takes `tile`: a tensor tiled already takes the
 * tiles that followed it along. */
export function retiled(
  state: Pick<State, "resolved" | "viewCfgs" | "planTiles">, tensorId: string, tile: readonly number[]
): Record<string, number[]> {
  const tiles = idRecord(state.planTiles);
  const before = tiles[tensorId];
  tiles[tensorId] = [...tile];
  if (before && !sameNumbers(before, tile)) retileFollowers(state, tiles, tensorId, before);
  return tiles;
}

/** The tile of a tiling that contains `element`. */
export const tileContaining = (tile: readonly number[], element: readonly number[]): number[] =>
  element.map((i, axis) => Math.floor(i / tile[axis]));

/**
 * Divide `tensorId` at `tile` and inspect the task holding `element`, together
 * with one history entry. Shared by the click that takes the tile under the
 * pointer and the drag that sets the extents first.
 */
export function inspectTask(
  state: State,
  set: (partial: Partial<State>) => void,
  tensorId: string,
  tile: number[],
  element: number[]
): void {
  const resolved = state.resolved!;
  // Callers offer extents from a gesture or a field; an invalid one changes nothing.
  if (checkTile(resolved, tensorId, tile)) return;
  const task = { tensorId, coord: tileContaining(tile, element) };
  const settled =
    sameNumbers(state.planTiles[tensorId] ?? [], tile) && sameTask(state.planTask, task);
  if (settled) {
    // Nothing moved. The operation highlight still follows the task, so that
    // clicking a tile again after looking elsewhere brings its row back.
    const selectedOp = operationForTensor(resolved, tensorId);
    if (selectedOp !== state.selectedOp) set({ selectedOp });
    return;
  }
  const tiles = retiled(state, tensorId, tile);
  // Only a first division tiles the operands: one that was cleared since is
  // fused on purpose, and inspecting another task must not undo that.
  const completedTiles = state.planTiles[tensorId] ? tiles : withProducedInputs(state, tiles, tensorId);
  const next = derivePlan(resolved, completedTiles, task, state);
  if (!next.planTask) return;
  set({
    workspaceHistory: recordWorkspace(state),
    selectedOp: operationForTensor(resolved, tensorId),
    ...next,
  });
}
