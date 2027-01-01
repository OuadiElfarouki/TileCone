/**
 * The steps of a task: its reduction, divided along the reduced loop axes (SYSTEM.md §Steps).
 * A step is the tile on the output axes and one chunk on each reduced axis. Its `reads`,
 * `needs` and `flops` are what any kernel running it touches, and nothing about how it holds
 * them (docs/STAGING.md, the scope rule).
 */

import { compareText } from "../order";
import { type DType, DTYPE_BYTES, dtypeFamily } from "../dtypes";
import { executeBoundedQuery } from "../executor";
import { nodeById, producerNode, type ResolvedGraph } from "../graph";
import {
  type IterationDomain,
  iterationBoxOfOutput,
  projectInput,
} from "../iteration";
import { byteFigure, figure, type Figure, maxFigures, sumFigures } from "../metrics";
import { opLabel } from "../ops/index";
import { limitsOf } from "../ops/limits";
import type { OpCtx, OpSpec } from "../ops/types";
import { type BoundedCone, type Crossing, nodeContext } from "../propagate";
import { type Box, canonicalize, count, isEmpty, iv, type Region, sameBox, sortRegion, unionOf } from "../region";
import { planLimitsOf, type PlanLimits } from "./limits";
import { familyOf, type StepSpec, type TaskRef, taskDemand, type TilePlan } from "./plan";
import { mixedRadix, PlanError, tileBox, tiles as tilesOf } from "./tile-family";

/** One reduced loop axis of a staged tensor, as the plan divides it. */
export type ReducedAxis = Readonly<{
  /** Index into the domain's axes. */
  axis: number;
  label: string;
  extent: number;
  chunk: number;
  /** Chunks along the axis; the last is shorter where `chunk` does not divide. */
  count: number;
}>;

export type Staged = Readonly<{
  staged: true;
  tensorId: string;
  /** The contraction's node, and the tensor it produces. */
  node: string;
  output: string;
  /** The nodes between the contraction and the tiled tensor - pointwise work
   * on the finished result and views of it - from the tiled tensor's producer
   * back toward the contraction. */
  epilogue: readonly string[];
  domain: IterationDomain;
  /** In loop order, outermost first. */
  reduced: readonly ReducedAxis[];
  /** Steps per task. */
  steps: number;
  accumulator: DType;
}>;

export type Unstaged = Readonly<{ staged: false; tensorId: string; reason: string }>;
export type Staging = Staged | Unstaged;

/** The dtype a running sum is held in when none is declared: `f32` for a
 * floating-point result, with the cast in the epilogue, and the result's own
 * dtype otherwise. */
export const defaultAccumulator = (result: DType): DType => (dtypeFamily(result) === "float" ? "f32" : result);

type Internal = { staging: Staging; spec?: OpSpec; ctx?: OpCtx };
const stagingCache = new WeakMap<TilePlan, Map<string, Internal>>();

const fail = (message: string): never => {
  throw new PlanError("PLAN_STEPS", message);
};

function isComputedInTask(plan: TilePlan, tensorId: string): boolean {
  return Boolean(plan.graph.tensors[tensorId].producer) && !plan.families.has(tensorId);
}

/**
 * Find the contraction a tiled tensor's tasks perform: back from the tensor
 * through pointwise operations and through data movement that reads one box
 * per box (`OpSpec.boxToBox`, and a permuting equation), following the one
 * operand each of them takes from inside the task. Stops with a reason at an
 * operation that is none of those nor a contraction, at one with no operand
 * computed in the task, and at one with two. Every operation walked through
 * maps one box to one box, which is what lets a task's accumulator be one box
 * of the contraction's result (`taskSteps`).
 */
function findContraction(
  plan: TilePlan,
  tensorId: string
): { node: string; output: string; epilogue: string[] } | { reason: string } {
  const { graph } = plan;
  const name = (id: string) => graph.tensors[id].name ?? id;
  const epilogue: string[] = [];
  let tensor = tensorId;
  for (;;) {
    const node = producerNode(graph, tensor)!;
    const { spec, ctx } = nodeContext(graph, node.id);
    if (spec.iteration) {
      const domain = spec.iteration(ctx);
      if (domain.axes.some((axis) => axis.role === "reduced")) return { node: node.id, output: tensor, epilogue };
      // An equation that sums nothing has one term per result element and no
      // reduction to divide. With one operand whose indices are all different
      // it is a permutation, which only rearranges what is behind it; an outer
      // product or a diagonal is where the walk stops.
      if (node.inputs.length !== 1 || new Set(domain.inputs[0]).size !== domain.inputs[0].length)
        return { reason: `${name(tensor)} is computed by ${opLabel(node)}, which reduces no axis` };
    } else if (!spec.pointwise && !(typeof spec.boxToBox === "function" ? spec.boxToBox(ctx) : spec.boxToBox))
      return { reason: `${name(tensor)} is computed by ${opLabel(node)}, which is not a contraction` };
    const computed = [...new Set(node.inputs.filter((id) => isComputedInTask(plan, id)))];
    if (computed.length === 0)
      return { reason: `no contraction is fused into the tasks of ${name(tensorId)}` };
    if (computed.length > 1)
      return {
        reason: `${opLabel(node)} combines ${computed.map(name).join(" and ")}, each computed in the task`,
      };
    epilogue.push(node.id);
    tensor = computed[0];
  }
}

/** A tiled tensor and every tensor its tasks compute on the way to it. */
export function computedInTasks(plan: TilePlan, tensorId: string): string[] {
  const seen = new Set([tensorId]);
  for (const id of seen)
    for (const input of producerNode(plan.graph, id)!.inputs) if (isComputedInTask(plan, input)) seen.add(input);
  return [...seen];
}

/** The same for one task, which may need nothing of some of them. */
export function computedInTask(plan: TilePlan, task: TaskRef): string[] {
  const { tensors } = taskDemand(plan, task);
  return computedInTasks(plan, task.tensorId).filter((id) => tensors.get(id)?.region.boxes.length);
}

/** What a kernel holds to compute these tensors that no figure counts (`OpSpec.holdsInside`), in words. */
export function heldUncounted(graph: ResolvedGraph, tensorIds: readonly string[]): string {
  const held = tensorIds.flatMap((id) => {
    const node = producerNode(graph, id);
    return (node && nodeContext(graph, node.id).spec.holdsInside) ?? [];
  });
  return [...new Set(held)].join(" and ");
}

/**
 * The steps one reduced axis of `extent` takes in chunks of `chunk`. An empty
 * reduced axis sums nothing, in one empty step: a chunk can only be declared
 * from 1 to the extent, so the chunk is 0 only on an empty axis taken whole.
 * The chunk search counts by this rule too, so its step counts are the ones the
 * plan's steps have.
 */
export function axisSteps(extent: number, chunk: number): number {
  return chunk === 0 ? 1 : Math.ceil(extent / chunk);
}

function buildStaging(plan: TilePlan, tensorId: string): Internal {
  const { graph } = plan;
  const name = (id: string) => graph.tensors[id].name ?? id;
  if (!plan.families.has(tensorId))
    throw new PlanError("PLAN_UNPLANNED", `the plan does not tile "${tensorId}"`);
  const declared: StepSpec | undefined = plan.steps.get(tensorId);
  const found = findContraction(plan, tensorId);
  if ("reason" in found) {
    if (
      declared &&
      (Object.keys(declared.chunk ?? {}).length || declared.order?.length || declared.accumulator)
    )
      fail(`"${tensorId}" has no steps to declare: ${found.reason}`);
    return { staging: { staged: false, tensorId, reason: found.reason } };
  }

  const node = nodeById(graph, found.node)!;
  const { spec, ctx } = nodeContext(graph, node.id);
  const domain = spec.iteration!(ctx);
  const reducedLabels = domain.axes.filter((a) => a.role === "reduced").map((a) => a.label);
  const listed = reducedLabels.length ? reducedLabels.join(", ") : "none";

  const order = declared?.order ?? reducedLabels;
  if (
    order.length !== reducedLabels.length ||
    new Set(order).size !== order.length ||
    order.some((label) => !reducedLabels.includes(label))
  )
    fail(
      `the step order of "${tensorId}" must name each reduced axis once (${listed}); got [${order.join(", ")}]`
    );

  const chunk = declared?.chunk ?? {};
  for (const [label, extent] of Object.entries(chunk)) {
    const axis = domain.axes.find((a) => a.label === label);
    if (!axis) fail(`"${tensorId}" has no loop axis "${label}"; its reduced axes are ${listed}`);
    else if (axis.role === "output")
      fail(`axis "${label}" of "${tensorId}" indexes the result, so its extent is the tile's, not a chunk`);
    else if (!Number.isInteger(extent) || extent < 1 || extent > axis.extent)
      fail(`chunk ${extent} on axis "${label}" of "${tensorId}" must be an integer from 1 to ${axis.extent}`);
  }

  const reduced: ReducedAxis[] = order.map((label) => {
    const axis = domain.axes.findIndex((a) => a.label === label);
    const extent = domain.axes[axis].extent;
    const size = chunk[label] ?? extent;
    return { axis, label, extent, chunk: size, count: axisSteps(extent, size) };
  });
  const steps = reduced.reduce((n, axis) => n * axis.count, 1);
  if (!Number.isSafeInteger(steps)) fail(`the step count of "${tensorId}" exceeds the safe integer range`);
  const outDType = graph.tensors[found.output].dtype;
  const accumulator = declared?.accumulator ?? defaultAccumulator(outDType);
  if (!Object.prototype.hasOwnProperty.call(DTYPE_BYTES, accumulator)) fail(`"${accumulator}" is not a dtype an accumulator can have`);
  else if (dtypeFamily(accumulator) !== dtypeFamily(outDType))
    fail(
      `the accumulator of "${tensorId}" is ${accumulator}, but ${name(found.output)} is ${outDType}: ` +
        `a running sum is held in the result's own kind of number`
    );

  return {
    spec,
    ctx,
    staging: {
      staged: true,
      tensorId,
      node: found.node,
      output: found.output,
      epilogue: found.epilogue,
      domain,
      reduced,
      steps,
      accumulator,
    },
  };
}

function internalOf(plan: TilePlan, tensorId: string): Internal {
  let byTensor = stagingCache.get(plan);
  if (!byTensor) stagingCache.set(plan, (byTensor = new Map()));
  let hit = byTensor.get(tensorId);
  if (!hit) byTensor.set(tensorId, (hit = buildStaging(plan, tensorId)));
  return hit;
}

/**
 * How the tasks of a tiled tensor divide their reduction, or why they have no
 * steps. Throws `PLAN_STEPS` when the plan declares steps the graph does not
 * support: an unknown or output axis, a chunk outside its axis, an order that
 * is not the reduced axes, an accumulator of another kind of number than the
 * result, a step count outside the safe integer range, or any declaration on
 * a tensor with no contraction.
 */
export function stagingOf(plan: TilePlan, tensorId: string): Staging {
  return internalOf(plan, tensorId).staging;
}

/**
 * A plan's step declarations with what the defaults already say left out: a
 * chunk of the whole axis, the operation's own loop order, the default
 * accumulator. Two spellings of one plan are then one value, for keeping,
 * undo and links alike. Throws as `stagingOf` does.
 */
export function canonicalSteps(plan: TilePlan): Record<string, StepSpec> {
  const out = Object.create(null) as Record<string, StepSpec>;
  for (const tensorId of plan.steps.keys()) {
    const staging = stagingOf(plan, tensorId);
    if (!staging.staged) continue;
    const chunk = Object.fromEntries(
      staging.reduced.filter((axis) => axis.chunk !== axis.extent).map((axis) => [axis.label, axis.chunk]));
    const order = staging.reduced.map((axis) => axis.label);
    const own = staging.domain.axes.filter((axis) => axis.role === "reduced").map((axis) => axis.label);
    const spec: StepSpec = {
      ...(Object.keys(chunk).length ? { chunk } : {}),
      ...(order.some((label, i) => label !== own[i]) ? { order } : {}),
      ...(staging.accumulator !== defaultAccumulator(plan.graph.tensors[staging.output].dtype)
        ? { accumulator: staging.accumulator } : {}),
    };
    if (Object.keys(spec).length) out[tensorId] = spec;
  }
  return out;
}

/** Check every step declaration of a plan against its graph. */
export function checkSteps(plan: TilePlan): void {
  for (const tensorId of plan.steps.keys()) stagingOf(plan, tensorId);
}

/** Check a proposed edit against the current tilings before applying it. */
export function checkStepDeclaration(plan: TilePlan, tensorId: string, declaration: StepSpec | null): PlanError | null {
  const steps = new Map(plan.steps);
  if (declaration) steps.set(tensorId, declaration);
  else steps.delete(tensorId);
  try {
    stagingOf({ ...plan, steps }, tensorId);
    return null;
  } catch (error) {
    if (error instanceof PlanError) return error;
    throw error;
  }
}

/** What a step reads at the frontier through one operand slot. */
export type StepRead = Crossing;

export type TaskSteps = Readonly<{
  task: TaskRef;
  staging: Staged;
  /** The region of the contraction's result the tile needs: the output
   * intervals of every step's box. */
  outBox: Box;
  accumulator: Readonly<{ dtype: DType; elements: number; bytes: Figure }>;
  /** What the epilogue reads, once per task. */
  epilogue: readonly StepRead[];
}>;

/**
 * The step structure of one task, or the reason it has none. `cone` is the
 * task's demand where the caller already has it.
 */
export function taskSteps(plan: TilePlan, task: TaskRef, cone?: BoundedCone): TaskSteps | Unstaged {
  const { staging } = internalOf(plan, task.tensorId);
  if (!staging.staged) return staging;
  const demand = cone ?? taskDemand(plan, task);
  const tile = tileBox(familyOf(plan, task), task.coord);
  if (
    demand.seed.tensorId !== task.tensorId ||
    demand.seed.region.boxes.length !== 1 ||
    !sameBox(demand.seed.region.boxes[0], tile)
  )
    throw new Error(`the cone given for task [${task.coord.join(", ")}] of "${task.tensorId}" is another task's`);
  // The epilogue is a chain of pointwise operations and box-to-box views from one tile, so
  // what it needs of the contraction's result is one box. Anything else is a fault in the
  // walk above, not in the plan.
  const region = demand.tensors.get(staging.output)?.region;
  if (!region || region.boxes.length !== 1 || !region.exact)
    throw new Error(
      `task [${task.coord.join(", ")}] of "${task.tensorId}" does not need one exact box of "${staging.output}"`
    );
  const outBox = region.boxes[0];
  const elements = count(region);
  const bytes = elements * DTYPE_BYTES[staging.accumulator];
  const epilogueNodes = new Set(staging.epilogue);
  return {
    task,
    staging,
    outBox,
    accumulator: {
      dtype: staging.accumulator,
      elements,
      bytes: Number.isSafeInteger(bytes)
        ? figure(bytes, "exact")
        : figure(0, "unknown", ["accumulator byte count exceeds safe integer range"]),
    },
    epilogue: demand.crossings.filter((c) => epilogueNodes.has(c.node)),
  };
}

export type Step = Readonly<{
  index: number;
  /** The chunk taken on each reduced axis, parallel to `staging.reduced`. */
  coord: readonly number[];
  /** The step's box of the contraction's iteration domain. */
  box: Box;
  reads: readonly StepRead[];
  /** Untiled tensors the step's terms use, the contraction's operands among
   * them, each with the region used. */
  needs: readonly { tensorId: string; region: Region }[];
  /** The work of the step's own terms. Work on what it `needs` is not included:
   * two steps may need the same element, and the task counts it once. */
  flops: Figure;
}>;

/** The iteration box of step `index`: steps are numbered in loop order, the
 * last reduced axis fastest. */
function stepBox(steps: TaskSteps, index: number): { coord: number[]; box: Box } {
  const { staging } = steps;
  if (!Number.isInteger(index) || index < 0 || index >= staging.steps)
    fail(`"${staging.tensorId}" has ${staging.steps} steps per task; there is no step ${index}`);
  const coord = mixedRadix(staging.reduced.map((axis) => axis.count), index);
  const box = [...iterationBoxOfOutput(staging.domain, steps.outBox)];
  staging.reduced.forEach((axis, i) => {
    const lo = coord[i] * axis.chunk;
    box[axis.axis] = iv(lo, Math.min(lo + axis.chunk, axis.extent));
  });
  return { coord, box };
}

const byStepRead = (a: StepRead, b: StepRead) =>
  compareText(a.tensorId, b.tensorId) || compareText(a.node, b.node) || a.slot - b.slot;

/** One step of a task. */
export function stepOf(plan: TilePlan, steps: TaskSteps, index: number): Step {
  const { staging } = steps;
  const { spec, ctx } = internalOf(plan, staging.tensorId);
  const graph: ResolvedGraph = plan.graph;
  const node = nodeById(graph, staging.node)!;
  const { coord, box } = stepBox(steps, index);
  const diagEnum = limitsOf(ctx!).diagEnum;

  // A tensor computed in the task is followed once, from everything the step's
  // terms use of it through any slot, so a read behind it is one row however
  // many slots it fills - as the task's own demand reports it.
  const reads: StepRead[] = [];
  const computed = new Map<string, Region[]>();
  node.inputs.forEach((tensorId, slot) => {
    const region = projectInput(staging.domain, slot, box, diagEnum);
    if (isEmpty(region)) return;
    if (isComputedInTask(plan, tensorId))
      computed.set(tensorId, [...(computed.get(tensorId) ?? []), region]);
    else reads.push({ node: node.id, slot, tensorId, region });
  });
  const needs = new Map<string, Region[]>();
  const behind = new Map<string, StepRead & { regions: Region[] }>();
  for (const [tensorId, regions] of computed) {
    const cone = executeBoundedQuery(graph, {
      tensorId,
      region: canonicalize(unionOf(regions)),
      direction: "backward",
      frontier: plan.frontier,
    });
    for (const crossing of cone.crossings) {
      const key = `${crossing.node}\u0000${crossing.slot}\u0000${crossing.tensorId}`;
      const row = behind.get(key);
      if (row) row.regions.push(crossing.region);
      else behind.set(key, { ...crossing, regions: [crossing.region] });
    }
    for (const [id, result] of cone.tensors)
      if (isComputedInTask(plan, id)) needs.set(id, [...(needs.get(id) ?? []), result.region]);
  }
  for (const { regions, ...row } of behind.values())
    reads.push(regions.length === 1 ? row : { ...row, region: sortRegion(canonicalize(unionOf(regions))) });

  const flops = spec!.flopsForIteration!(box, ctx!);
  return {
    index,
    coord,
    box,
    reads: reads.sort(byStepRead),
    needs: [...needs.entries()]
      .sort(([a], [b]) => compareText(a, b))
      .map(([tensorId, regions]) => ({ tensorId, region: canonicalize(unionOf(regions)) })),
    flops: Number.isSafeInteger(flops)
      ? figure(flops, "exact")
      : figure(0, "unknown", ["FLOP count exceeds safe integer range"]),
  };
}

/** Every step of a task, in loop order. */
export function* stepsOf(plan: TilePlan, steps: TaskSteps): Generator<Step> {
  for (let index = 0; index < steps.staging.steps; index++) yield stepOf(plan, steps, index);
}

/** What a step reads of each tensor, each element once however many slots or
 * operations read it. */
export type StepPayload = Readonly<{
  tensors: readonly { tensorId: string; region: Region; bytes: Figure }[];
  /** Bytes the step reads at the frontier, summed over tensors. */
  bytes: Figure;
}>;

export function stepPayload(plan: TilePlan, step: Step): StepPayload {
  return payloadOf(plan, step.reads);
}

/** The same measure over any rows of reads: a task's whole demand, for one. */
export function payloadOf(
  plan: TilePlan,
  reads: readonly { tensorId: string; region: Region }[]
): StepPayload {
  const byTensor = new Map<string, Region[]>();
  for (const read of reads)
    byTensor.set(read.tensorId, [...(byTensor.get(read.tensorId) ?? []), read.region]);
  const tensors = [...byTensor.entries()]
    .sort(([a], [b]) => compareText(a, b))
    .map(([tensorId, regions]) => {
      const region = canonicalize(unionOf(regions));
      return { tensorId, region, bytes: byteFigure(plan.graph.tensors[tensorId], count(region), region) };
    });
  return { tensors, bytes: sumFigures(tensors.map((t) => t.bytes)) };
}

/**
 * Whether a step's payload is the same wherever the step sits, given its interval lengths.
 * True where every operand of the contraction is read directly, each a different tensor
 * addressed by distinct loop axes: a step then reads one box of each, whose size is the
 * product of the step's interval lengths. So the first task's first step (every chunk whole)
 * is the largest of the family and a task's last step (every tail) its smallest. Anything
 * between a read and the contraction, a tensor in two slots or a diagonal makes position
 * matter.
 */
export function stepsPositionFree(plan: TilePlan, staging: Staged): boolean {
  const operands = nodeById(plan.graph, staging.node)!.inputs;
  return (
    new Set(operands).size === operands.length &&
    operands.every((id) => !isComputedInTask(plan, id)) &&
    staging.domain.inputs.every((access) => new Set(access).size === access.length)
  );
}

/** Where a payload stands against a stated budget. A payload that is only an
 * upper bound can prove "within" and cannot prove "over". */
export type Verdict = "within" | "over" | "unknown";

export function budgetVerdict(bytes: { value: number | null; status: string }, limit: number | undefined): Verdict | null {
  if (limit === undefined) return null;
  if (bytes.value === null) return "unknown";
  if (bytes.value <= limit) return bytes.status === "exact" || bytes.status === "upper" ? "within" : "unknown";
  return bytes.status === "exact" || bytes.status === "lower" ? "over" : "unknown";
}

/** The largest step of a family and its largest accumulator, or why they were
 * not measured. A tensor without steps is one step per task: the whole demand. */
export type FamilyPayload =
  | Readonly<{ status: "measured"; staged: boolean; stepsPerTask: number; stepBytes: Figure; accumulatorBytes: Figure | null }>
  | Readonly<{ status: "unmeasured"; staged: boolean; stepsPerTask: number; reason: string }>;

/**
 * Measure a family's largest step within `limits.payloadEvaluations` evaluations: one step
 * when `stepsPositionFree`, otherwise every step of every task, and a family needing more is
 * declined with the count, never sampled.
 */
export function familyPayload(plan: TilePlan, tensorId: string, options: { limits?: PlanLimits } = {}): FamilyPayload {
  const work = planLimitsOf(options).payloadEvaluations;
  const { staging } = internalOf(plan, tensorId);
  const family = plan.families.get(tensorId)!; // internalOf checks that the tensor is planned.
  if (family.count === 0) {
    const zero = figure(0, "exact");
    return {
      status: "measured",
      staged: staging.staged,
      stepsPerTask: staging.staged ? staging.steps : 1,
      stepBytes: zero,
      accumulatorBytes: staging.staged ? zero : null,
    };
  }
  const tasks = function* (): Generator<TaskRef> {
    for (const coord of tilesOf(family)) yield { tensorId, coord };
  };
  if (!staging.staged) {
    if (family.count > work)
      return { status: "unmeasured", staged: false, stepsPerTask: 1, reason: `${family.count} tasks to measure` };
    const each = [...tasks()].map((task) => payloadOf(plan, taskDemand(plan, task).crossings).bytes);
    return { status: "measured", staged: false, stepsPerTask: 1, stepBytes: maxFigures(each), accumulatorBytes: null };
  }
  const stepsPerTask = staging.steps;
  if (stepsPositionFree(plan, staging)) {
    const first = taskSteps(plan, { tensorId, coord: family.grid.map(() => 0) });
    if (!("staging" in first)) throw new Error(`"${tensorId}" lost its steps`);
    return {
      status: "measured",
      staged: true,
      stepsPerTask,
      stepBytes: stepPayload(plan, stepOf(plan, first, 0)).bytes,
      accumulatorBytes: first.accumulator.bytes,
    };
  }
  if (family.count * stepsPerTask > work)
    return {
      status: "unmeasured",
      staged: true,
      stepsPerTask,
      reason: `${family.count} tasks of ${stepsPerTask} step${stepsPerTask === 1 ? "" : "s"} to measure`,
    };
  const payloads: Figure[] = [];
  const accumulators: Figure[] = [];
  for (const task of tasks()) {
    const steps = taskSteps(plan, task);
    if (!("staging" in steps)) throw new Error(`"${tensorId}" lost its steps`);
    accumulators.push(steps.accumulator.bytes);
    for (const step of stepsOf(plan, steps)) payloads.push(stepPayload(plan, step).bytes);
  }
  return { status: "measured", staged: true, stepsPerTask, stepBytes: maxFigures(payloads), accumulatorBytes: maxFigures(accumulators) };
}

/** The largest step of one task, or why it was not measured. `index` is the
 * first step with the largest payload and `uniform` says every step reads the
 * same, so there is no larger one to go to. Where `bytes` is an upper bound
 * both are facts about the steps' bounds. */
export type TaskLargestStep =
  | Readonly<{ status: "measured"; index: number; bytes: Figure; uniform: boolean }>
  | Readonly<{ status: "unmeasured"; reason: string }>;

/**
 * Measure one task's largest step within `limits.taskStepEvaluations` steps: the first and
 * last when `stepsPositionFree`, otherwise every step, and a task with more is declined with
 * the count, never sampled.
 */
export function taskLargestStep(plan: TilePlan, steps: TaskSteps, options: { limits?: PlanLimits } = {}): TaskLargestStep {
  const work = planLimitsOf(options).taskStepEvaluations;
  const count = steps.staging.steps;
  const positionFree = stepsPositionFree(plan, steps.staging);
  if (!positionFree && count > work) return { status: "unmeasured", reason: `${count} steps to measure` };
  const indices = positionFree ? [...new Set([0, count - 1])] : Array.from({ length: count }, (_, i) => i);
  const figures: Figure[] = [];
  let best = { index: 0, value: -1 };
  let smallest = Infinity;
  for (const index of indices) {
    const bytes = stepPayload(plan, stepOf(plan, steps, index)).bytes;
    if (bytes.value === null)
      return { status: "unmeasured", reason: `step ${index + 1} reads an unknown number of bytes${bytes.reasons.length ? `: ${bytes.reasons.join("; ")}` : ""}` };
    if (bytes.value > best.value) best = { index, value: bytes.value };
    smallest = Math.min(smallest, bytes.value);
    figures.push(bytes);
  }
  return { status: "measured", index: best.index, bytes: maxFigures(figures), uniform: smallest === best.value };
}
