/**
 * How steps, chunks and the budget are worded and typed in the Plan view.
 * Pure: the panel renders what these return, and the tests read them directly.
 */

import { DTYPES, dtypeFamily, type DType } from "../core/dtypes";
import { nodeById } from "../core/graph";
import type { StepSpec, TilePlan } from "../core/plan/plan";
import { type Figure, maxFigures } from "../core/metrics";
import type { ChunkFit } from "../core/plan/chunking";
import { defaultAccumulator, familyPayload, type Staged } from "../core/plan/steps";
import { formatBytes, formatFigure } from "./format";

/**
 * What the author would call each reduced axis of a contraction, parallel to
 * `staging.reduced`.
 *
 * The engine keys a chunk by the loop label, and a `matmul`'s label is an
 * internal `k` the source never wrote. The reader knows the axis by the name
 * they gave it on an operand, or failing that by the symbol that sizes it, so
 * those come first; the label is the fallback, and also what two axes fall
 * back to when their preferred names are the same. If that fallback collides
 * with another preferred name, use loop labels throughout so every axis can
 * be named unambiguously in the order field.
 */
export function reducedAxisNames(plan: TilePlan, staging: Staged): string[] {
  const node = nodeById(plan.graph, staging.node)!;
  const preferred = staging.reduced.map((axis) => {
    const names = new Set<string>();
    const symbols = new Set<string>();
    node.inputs.forEach((tensorId, slot) => {
      const tensor = plan.graph.tensors[tensorId];
      staging.domain.inputs[slot].forEach((loopAxis, tensorAxis) => {
        if (loopAxis !== axis.axis) return;
        const name = tensor.axisNames?.[tensorAxis];
        if (name) names.add(name);
        const symbol = tensor.symShape[tensorAxis];
        if (typeof symbol === "string") symbols.add(symbol);
      });
    });
    if (names.size === 1) return [...names][0];
    if (symbols.size === 1) return [...symbols][0];
    return axis.label;
  });
  const names = preferred.map((name, i) =>
    preferred.filter((other) => other === name).length === 1 ? name : staging.reduced[i].label
  );
  return new Set(names).size === names.length ? names : staging.reduced.map((axis) => axis.label);
}

/**
 * A chunk as typed: a whole number from 1 to the axis, or nothing, `all`,
 * `whole` or the axis's own extent for the whole axis in one step.
 */
export function parseChunk(text: string, extent: number): number | "whole" | null {
  const trimmed = text.trim().toLowerCase();
  if (trimmed === "" || trimmed === "all" || trimmed === "whole") return "whole";
  if (!/^\d+$/.test(trimmed)) return null;
  const value = Number(trimmed);
  if (!Number.isSafeInteger(value) || value < 1 || value > extent) return null;
  return value === extent ? "whole" : value;
}

/** A declaration with empty parts left out, or null when nothing is declared. */
function declaration(chunk: Record<string, number>, order: readonly string[] | undefined, accumulator: DType | undefined): StepSpec | null {
  const next: { chunk?: Record<string, number>; order?: readonly string[]; accumulator?: DType } = {};
  if (Object.keys(chunk).length) next.chunk = chunk;
  if (order?.length) next.order = order;
  if (accumulator) next.accumulator = accumulator;
  return Object.keys(next).length ? next : null;
}

/**
 * A step declaration with one axis's chunk set or cleared, or null when that
 * leaves nothing declared. The loop order and accumulator are kept.
 */
export function withChunk(spec: StepSpec | undefined, label: string, chunk: number | "whole"): StepSpec | null {
  const chunks = { ...(spec?.chunk ?? {}) };
  if (chunk === "whole") delete chunks[label];
  else chunks[label] = chunk;
  return declaration(chunks, spec?.order, spec?.accumulator);
}

/** The reduced axes' labels in the order the operation declares them: the
 * loop order of a tensor that declares none. */
export const defaultOrder = (staging: Staged): string[] =>
  staging.domain.axes.filter((axis) => axis.role === "reduced").map((axis) => axis.label);

/**
 * A loop order as typed: every reduced axis once, outermost first, by the name
 * the panel shows for it or by its loop label, separated by commas or spaces.
 * `names` is parallel to `staging.reduced`. Returns the labels, or null.
 */
export function parseOrder(text: string, staging: Staged, names: readonly string[]): string[] | null {
  const tokens = text.trim().split(/[\s,]+/).filter(Boolean);
  if (tokens.length !== staging.reduced.length) return null;
  const labels = tokens.map((token) => {
    const byName = names.indexOf(token);
    if (byName >= 0) return staging.reduced[byName].label;
    return staging.reduced.find((axis) => axis.label === token)?.label;
  });
  if (labels.some((label) => label === undefined) || new Set(labels).size !== labels.length) return null;
  return labels as string[];
}

/** A step declaration with the loop order set; the operation's own order is
 * no declaration. Null when that leaves nothing declared. */
export function withOrder(spec: StepSpec | undefined, order: readonly string[], staging: Staged): StepSpec | null {
  const own = defaultOrder(staging);
  const declared = order.every((label, i) => label === own[i]) ? undefined : [...order];
  return declaration({ ...(spec?.chunk ?? {}) }, declared, spec?.accumulator);
}

/** The dtypes a tensor's running sum may be held in: the result's own kind of
 * number, in the engine's dtype order. */
export function accumulatorChoices(plan: TilePlan, staging: Staged): DType[] {
  const family = dtypeFamily(plan.graph.tensors[staging.output].dtype);
  return DTYPES.filter((dtype) => dtypeFamily(dtype) === family);
}

/** A step declaration with the accumulator dtype set; the default dtype is no
 * declaration. Null when that leaves nothing declared. */
export function withAccumulator(spec: StepSpec | undefined, dtype: DType, plan: TilePlan, staging: Staged): StepSpec | null {
  const own = defaultAccumulator(plan.graph.tensors[staging.output].dtype);
  return declaration({ ...(spec?.chunk ?? {}) }, spec?.order, dtype === own ? undefined : dtype);
}

const UNITS: Record<string, number> = { b: 1, kb: 1024, kib: 1024, mb: 1 << 20, mib: 1 << 20, gb: 1 << 30, gib: 1 << 30 };

/** Editable budgets must survive a focus/blur round trip without rounding. */
export function formatBudgetBytes(bytes: number): string {
  const compact = formatBytes(bytes);
  return parseBytes(compact) === bytes ? compact : `${bytes} B`;
}

/** Keep an unchanged restored value even when it is outside the input parser's
 * whole-byte range. New entries still follow the ordinary byte-count rules. */
export function parseBudgetBytes(text: string, current: number): number | null {
  return text.trim() === formatBudgetBytes(current) ? current : parseBytes(text);
}

/**
 * A byte count as typed: `99 KB`, `99KiB`, `1.5 MB`, `4096`, `4096 B`. Units
 * are binary, as `formatBytes` prints them. At least one byte, rounded to a
 * whole number of them.
 */
export function parseBytes(text: string): number | null {
  const match = /^\s*(\d+(?:\.\d+)?)\s*([a-z]*)\s*$/i.exec(text);
  if (!match) return null;
  const unit = UNITS[match[2].toLowerCase() || "b"];
  if (unit === undefined) return null;
  const bytes = Math.round(Number(match[1]) * unit);
  return Number.isSafeInteger(bytes) && bytes >= 1 ? bytes : null;
}

/** The largest step and accumulator over every tiled tensor of a plan, or why
 * they were not measured. `accumulator` is null where no task has one. */
export type PlanPayload = { step: Figure | null; accumulator: Figure | null; unmeasured: string | null };

export function planPayload(plan: TilePlan): PlanPayload {
  const steps: Figure[] = [];
  const accumulators: Figure[] = [];
  for (const id of plan.families.keys()) {
    const payload = familyPayload(plan, id);
    // The others' maximum would read as the plan's, which could be larger.
    if (payload.status === "unmeasured")
      return { step: null, accumulator: null, unmeasured: `${plan.graph.tensors[id].name}: ${payload.reason}` };
    steps.push(payload.stepBytes);
    if (payload.accumulatorBytes) accumulators.push(payload.accumulatorBytes);
  }
  return {
    step: steps.length ? maxFigures(steps) : null,
    accumulator: accumulators.length ? maxFigures(accumulators) : null,
    unmeasured: null,
  };
}

/** One reduced axis the source never named needs no name beside its chunk: the
 * loop label would be the operation's own, not the author's. */
export const axisNeedsName = (staging: Staged, names: readonly string[], i: number): boolean =>
  !(staging.reduced.length === 1 && names[i] === staging.reduced[i].label);

/**
 * What the row says under a step over the budget: the chunks that bring it
 * within, or why none are offered. Each is something measured; what a smaller
 * tile or another tensor written to memory would read is not, and is not said.
 * Only the axes whose chunk would change are named. `names` is parallel to
 * `staging.reduced`.
 */
export function chunkFitText(fit: ChunkFit, staging: Staged, names: readonly string[]): string {
  if (fit.status === "unchecked") return `chunks not all checked: ${fit.reason}`;
  const bytes = formatFigure(fit.bytes, formatBytes);
  if (fit.status === "none") return `no chunk fits: at chunk 1 a step still reads ${bytes}`;
  if (fit.status === "bounded") return `no chunk is known to fit: at chunk 1 a step reads ${bytes}`;
  const chunks = staging.reduced.flatMap((axis, i) => {
    const chunk = fit.spec.chunk?.[axis.label] ?? axis.extent;
    if (chunk === axis.chunk) return [];
    const size = chunk === axis.extent ? "all" : String(chunk);
    return [axisNeedsName(staging, names, i) ? `${names[i]} ${size}` : size];
  });
  return `chunk ${chunks.join(", ")} fits: ${fit.steps} step${fit.steps === 1 ? "" : "s"} of up to ${bytes}`;
}
