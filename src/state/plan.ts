/** Plan derivation shared by the plan actions and graph loading. */

import { nodeById, producerNode, ResolvedGraph } from "../core/graph";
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
  declared: readonly Record<string, StepSpec>[] = [],
  keptLinks: readonly PlanLinks[] = []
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
    const links = checkedPlanLinks(resolved, tiles, idRecord(keptLinks[i] ?? {}));
    plans.push({ id: plans.length + 1, tiles: idRecord(tiles), steps, ...(Object.keys(links).length ? { links } : {}), total, unwritten });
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
 * Who sets each tile of a plan. A tensor mapped to a consumer follows it: its
 * tile is what one task of that consumer reads of it (`inputTiles`), and it
 * moves when the consumer is retiled. A tensor mapped to null was fused on
 * purpose, so a consumer's first division leaves it fused. A tiled tensor
 * absent here is fixed at the tile it was given.
 *
 * Kept as a record rather than read off the extents: a tile chosen by hand can
 * equal the one the consumer would give, and must still stay where it was put.
 */
export type PlanLinks = Record<string, string | null>;

export const NO_PLAN_LINKS: PlanLinks = idRecord<string | null>();

/** The tile `tensorId` takes following `consumer` in `tiles`, or null when the
 * consumer is not tiled, does not read it, or reads it at no plannable tile. */
export function followedTile(
  resolved: ResolvedGraph, tiles: Record<string, number[]>, tensorId: string, consumer: string
): number[] | null {
  const tile = tiles[consumer];
  if (!tile || !resolved.tensors[tensorId]?.producer || !producerNode(resolved, consumer)?.inputs.includes(tensorId)) return null;
  const wanted = inputTiles(resolved, consumer, tile).get(tensorId);
  return wanted && !checkTile(resolved, tensorId, wanted) ? wanted : null;
}

/** The tiled tensors `tensorId` can follow: those that read it directly and
 * give it a plannable tile. */
export function followOptions(plan: TilePlan, tensorId: string): string[] {
  const graph = plan.graph;
  const tiles = Object.fromEntries([...plan.families].map(([id, family]) => [id, [...family.tile]]));
  const readers = new Set((graph.consumers[tensorId] ?? []).flatMap(({ nodeId }) => nodeById(graph, nodeId)?.outputs ?? []));
  return [...readers].filter((id) => followedTile(graph, tiles, tensorId, id));
}

/**
 * The links that still hold for `tiles`: a follower and the tensor it follows
 * both tiled, at the tile that tensor gives it; a fused record on an untiled
 * produced tensor. Others are dropped, which leaves a tiled tensor fixed, so a
 * link is never shown for a tile it does not describe. Returns `links` itself
 * when all of them hold.
 */
export function checkedPlanLinks(
  resolved: ResolvedGraph, tiles: Record<string, number[]>, links: PlanLinks
): PlanLinks {
  const kept = idRecord<string | null>();
  let dropped = false;
  for (const [id, consumer] of Object.entries(links)) {
    const holds = consumer === null
      ? !!resolved.tensors[id]?.producer && !tiles[id]
      : !!tiles[id] && sameNumbers(followedTile(resolved, tiles, id, consumer) ?? [], tiles[id]);
    if (holds) kept[id] = consumer;
    else dropped = true;
  }
  return dropped ? kept : links;
}

/**
 * Tiling a consumer also tiles the produced tensors it reads.
 *
 * An untiled tensor is computed inside every task that reads it, so tiling the
 * consumer alone would open on a task that recomputes its whole upstream graph
 * and names no producer. Starting from one operation per task shows the
 * interface the view is for; clearing an operand's tiling is then what fuses
 * it. Each operand takes what one consumer task reads of it and follows the
 * consumer, a suggestion that editing its tile turns into a fixed choice. An
 * operand fused on purpose, or whose card has its own tile, is left to that.
 * Changes `tiles` and `links` in place.
 */
function tileProducedInputs(
  state: Pick<State, "resolved" | "gridTile" | "axisTiles" | "viewCfgs">,
  tiles: Record<string, number[]>,
  links: PlanLinks,
  tensorId: string
): void {
  const resolved = state.resolved!;
  const node = producerNode(resolved, tensorId);
  if (!node) return;
  for (const input of new Set(node.inputs)) {
    if (!resolved.tensors[input]?.producer || tiles[input] || links[input] === null) continue;
    const followed = state.viewCfgs[input]?.tile ? null : followedTile(resolved, tiles, input, tensorId);
    tiles[input] = followed ?? defaultPlanTile(resolved, input, state, state.viewCfgs);
    if (followed) links[input] = tensorId;
  }
}

/** Retile the tensors that follow `tensorId`, upstream through the plan. A
 * follower its new tile gives no plannable tile becomes fixed where it is.
 * Changes `tiles` and `links` in place. */
function retileFollowers(
  resolved: ResolvedGraph, tiles: Record<string, number[]>, links: PlanLinks, tensorId: string
): void {
  for (const [id, consumer] of Object.entries(links)) {
    if (consumer !== tensorId) continue;
    const wanted = followedTile(resolved, tiles, id, tensorId);
    if (!wanted) delete links[id];
    else if (!sameNumbers(wanted, tiles[id])) {
      tiles[id] = wanted;
      retileFollowers(resolved, tiles, links, id);
    }
  }
}

export type PlanTiling = { tiles: Record<string, number[]>; links: PlanLinks };
type TilingState = Pick<State, "resolved" | "viewCfgs" | "planTiles" | "planLinks" | "gridTile" | "axisTiles">;

/** The tiling after `tensorId` takes `tile` by an edit: the tensor becomes
 * fixed, and the tensors following it move along. */
export function retiled(state: TilingState, tensorId: string, tile: readonly number[]): PlanTiling {
  const tiles = idRecord(state.planTiles);
  const links = idRecord(state.planLinks);
  tiles[tensorId] = [...tile];
  delete links[tensorId];
  retileFollowers(state.resolved!, tiles, links, tensorId);
  return { tiles, links };
}

/**
 * The tiling after a tensor is divided from the panel's form or the canvas: as
 * `retiled`, and a first division also tiles its produced operands as
 * followers. Every control that creates a tiling comes here, so the same
 * extents give the same plan whichever one was used.
 */
export function divided(state: TilingState, tensorId: string, tile: readonly number[]): PlanTiling {
  const next = retiled(state, tensorId, tile);
  if (!state.planTiles[tensorId]) tileProducedInputs(state, next.tiles, next.links, tensorId);
  return next;
}

/**
 * The tiling after `tensorId` stops being tiled. An intermediate is then fused,
 * and recorded so, so a later first division of a consumer leaves it fused; a
 * graph output is only unwritten. Tensors that followed it become fixed.
 */
export function untiled(state: Pick<State, "resolved" | "planTiles" | "planLinks">, tensorId: string): PlanTiling {
  const tiles = idRecord(state.planTiles);
  const links = idRecord(state.planLinks);
  delete tiles[tensorId];
  for (const [id, consumer] of Object.entries(links)) if (consumer === tensorId) delete links[id];
  if (state.resolved!.consumers[tensorId]?.length) links[tensorId] = null;
  else delete links[tensorId];
  return { tiles, links };
}

/** The tiling after `tensorId` follows `consumer`, or null when it cannot. */
export function following(state: TilingState, tensorId: string, consumer: string): PlanTiling | null {
  const resolved = state.resolved!;
  const tile = followedTile(resolved, state.planTiles, tensorId, consumer);
  if (!tile) return null;
  const tiles = idRecord(state.planTiles);
  const links = idRecord(state.planLinks);
  const first = !tiles[tensorId];
  tiles[tensorId] = tile;
  links[tensorId] = consumer;
  if (first) tileProducedInputs(state, tiles, links, tensorId);
  else retileFollowers(resolved, tiles, links, tensorId);
  return { tiles, links };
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
  // Inspecting a task of a tensor already tiled at `tile` changes no tiling,
  // and so no ownership either.
  const current = state.planTiles[tensorId];
  const { tiles, links } = current && sameNumbers(current, tile)
    ? { tiles: state.planTiles, links: state.planLinks }
    : divided(state, tensorId, tile);
  const next = derivePlan(resolved, tiles, task, state);
  if (!next.planTask) return;
  set({
    workspaceHistory: recordWorkspace(state),
    selectedOp: operationForTensor(resolved, tensorId),
    selectedGroup: null,
    ...next,
    planLinks: checkedPlanLinks(resolved, next.planTiles, links),
  });
}
