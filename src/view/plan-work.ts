/**
 * The whole-plan figures as rows, shared by one plan's totals and a comparison
 * of several. The rows are fixed in number and order, so plans read side by
 * side line up.
 */

import { ratioFigure, type Figure } from "../core/metrics";
import { producerPage, taskSupplyOf, type Work } from "../core/plan/interfaces";
import type { TaskRef, TilePlan } from "../core/plan/plan";
import { repeatedComputation } from "../core/plan/repetition";
import { formatBoxIndices } from "../core/region";
import { tileOrdinal } from "../core/plan/tile-family";
import { FIGURE_MARK, fmt, formatBytes, formatFigure } from "./format";

export type WorkRow = {
  label: string;
  /** What the row means, for its tooltip. */
  title: string;
  /** The row's figure for one plan. */
  figure: (work: Work) => Figure;
  /** The figure as a cell, without a unit: the label carries it. */
  format: (value: number) => string;
};

export const WORK_ROWS: readonly WorkRow[] = [
  {
    label: "tasks",
    title: "one task per tile of every tiled tensor",
    figure: (w) => ({ value: w.tasks, status: "exact", reasons: [] }),
    format: String,
  },
  {
    label: "dependencies",
    title: "producer tasks each task reads from, summed over tasks",
    figure: (w) => w.dependencies,
    format: String,
  },
  { label: "FLOPs", title: "work summed over tasks", figure: (w) => w.flops, format: fmt },
  {
    label: "recomputed",
    title:
      "work more than one task does: an untiled tensor several tasks compute, or a row statistic every tile across a normalised axis computes again",
    figure: (w) => w.recomputed,
    format: fmt,
  },
  {
    label: "read",
    title: "what the tasks read, each task counted separately: no reuse between tasks",
    figure: (w) => w.read,
    format: formatBytes,
  },
  {
    label: "distinct read",
    title: "what the tasks read, each element counted once",
    figure: (w) => w.readDistinct,
    format: formatBytes,
  },
  { label: "written", title: "every tiled tensor, once", figure: (w) => w.written, format: formatBytes },
  {
    label: "FLOP / byte",
    title: "FLOPs per byte read or written",
    figure: (w) => w.intensity,
    format: (v) => v.toFixed(2),
  },
];

/** One row's cell for one plan, with the mark its status earns. */
export const workCell = (row: WorkRow, work: Work): string => formatFigure(row.figure(work), row.format);

/**
 * How a kept plan's figure compares with the current plan's, as a signed
 * percentage, or null when either has no number or the current one is zero.
 *
 * The change is a ratio, so it takes the ratio's status: marked `~` when
 * either side is a bound, since two bounds can hide any difference between the
 * quantities, including one where they read the same.
 */
export function workChange(row: WorkRow, kept: Work, current: Work): string | null {
  const now = row.figure(current);
  const ratio = ratioFigure(row.figure(kept), now);
  if (ratio.value === null || now.value === 0) return null;
  const change = 100 * (ratio.value - 1);
  const text =
    Math.abs(change) < 0.05
      ? "same as the current plan"
      : `${change > 0 ? "+" : ""}${change.toFixed(Math.abs(change) < 10 ? 1 : 0)}% against the current plan`;
  return FIGURE_MARK[ratio.status] + text;
}

/**
 * A cell's tooltip: its change against the current plan when it is a kept
 * plan's, and the reasons its own figure is qualified.
 */
export function workCellTitle(row: WorkRow, work: Work, current: Work | null): string | undefined {
  const parts: string[] = [];
  const change = current && work !== current ? workChange(row, work, current) : null;
  if (change) parts.push(change);
  const reasons = row.figure(work).reasons;
  if (reasons.length) parts.push(reasons.join("; "));
  return parts.length ? parts.join(" · ") : undefined;
}

/** A tiling in words: each tiled tensor with its extents, by name. */
export function describeTiling(
  tiles: Readonly<Record<string, readonly number[]>>,
  nameOf: (tensorId: string) => string
): string {
  const parts = Object.entries(tiles)
    .map(([id, tile]) => ({ name: nameOf(id), tile }))
    .sort((a, b) => a.name.localeCompare(b.name))
    .map(({ name, tile }) => `${name} ${tile.length ? tile.join("×") : "scalar"}`);
  return parts.length ? parts.join(", ") : "nothing tiled";
}

/**
 * What a plan changes from another, as the plan's own decisions: which
 * tensors it fuses, materializes, retiles, or starts or stops writing. Names
 * the decisions and not their effects - the figures report those, and one
 * change can move several figures for reasons a sentence would only guess at.
 */
export function describeTilingChange(
  from: Readonly<Record<string, readonly number[]>>,
  to: Readonly<Record<string, readonly number[]>>,
  isOutput: (tensorId: string) => boolean,
  nameOf: (tensorId: string) => string
): string[] {
  const extents = (tile: readonly number[]) => (tile.length ? tile.join("×") : "scalar");
  return [...new Set([...Object.keys(from), ...Object.keys(to)])]
    .sort((a, b) => nameOf(a).localeCompare(nameOf(b)))
    .flatMap((id) => {
      const before = from[id];
      const after = to[id];
      const name = nameOf(id);
      if (before && !after) return [isOutput(id) ? `stops writing ${name}` : `fuses ${name} into its consumers`];
      if (!before && after) return [isOutput(id) ? `writes ${name}` : `materializes ${name}`];
      if (before.length === after!.length && before.every((extent, axis) => extent === after![axis])) return [];
      return [`retiles ${name} ${extents(before)} → ${extents(after!)}`];
    });
}

/** Only exact differences between plans producing the same outputs are
 * actionable. A shared slice illustrates repetition without attributing
 * the entire difference to one operation. */
export function describePlanChange(
  label: string,
  from: { tiles: Record<string, number[]>; work: Work; plan: TilePlan },
  to: { tiles: Record<string, number[]>; work: Work | null; plan: TilePlan | null },
  isOutput: (tensorId: string) => boolean,
  nameOf: (tensorId: string) => string
): string {
  const changes = describeTilingChange(from.tiles, to.tiles, isOutput, nameOf);
  const list = changes.length < 2 ? changes.join("") : changes.slice(0, -1).join(", ") + " and " + changes[changes.length - 1];
  const intro = changes.length ? `From ${label}, the current plan ${list}.` : `Same tiling as ${label}, different step settings.`;
  if (!to.work || !to.plan) return intro;
  const current = to.plan;
  if (Object.keys(from.tiles).some(id => isOutput(id) && !current.families.has(id)) ||
      Object.keys(to.tiles).some(id => isOutput(id) && !from.plan.families.has(id)))
    return intro + " Output coverage differs. Totals cover different work.";
  const parts = [intro];
  for (const key of ["written", "read", "recomputed"] as const) {
    const before = from.work[key];
    const after = to.work[key];
    if (before.status !== "exact" || after.status !== "exact" || before.value === null || after.value === null) continue;
    const delta = after.value - before.value;
    if (!delta) continue;
    const direction = delta < 0 ? "less" : "more";
    if (key !== "recomputed") {
      const amount = formatBytes(Math.abs(delta));
      if (key === "written") {
        const removed = Object.keys(from.tiles).filter(id => !current.families.has(id));
        const added = Object.keys(to.tiles).filter(id => !from.plan.families.has(id));
        if (removed.length === 1 && !added.length)
          parts.push(`Skipping the write of ${nameOf(removed[0])} saves ${amount}.`);
        else if (added.length === 1 && !removed.length)
          parts.push(`Writing ${nameOf(added[0])} adds ${amount}.`);
        else parts.push(`Writes ${amount} ${direction}.`);
      } else parts.push(`Tasks read ${amount} ${direction} in total.`);
      continue;
    }
    parts.push(after.value === 0 ? `Eliminates ${fmt(before.value)} recomputed FLOPs.`
      : `${fmt(Math.abs(delta))} ${delta < 0 ? "fewer" : "more"} recomputed FLOPs.`);
    const witness = repeatedComputation(delta > 0 ? to.plan : from.plan);
    if (witness) {
      const { first, second, tensorId, box } = witness;
      const name = nameOf(first.tensorId);
      parts.push(`In ${delta > 0 ? "the current plan" : label}, ${taskName(name, first.coord)} and ${taskName(name, second.coord)} both compute ${nameOf(tensorId)}[${formatBoxIndices(box)}].`);
    }
  }
  return parts.join(" ");
}

export { readOrder } from "../core/plan/plan";

/** A task by tensor name and tile coordinate. The element slice goes beside it. */
export const taskName = (name: string, coord: readonly number[]): string =>
  coord.length ? `${name} (${coord.join(", ")})` : name;

/**
 * The tiles of one producer family that a task reads, by ordinal within that
 * family, each mapped to whether the dependency is definite. Only that
 * producer's group is paged, so the cost follows the producer's tiles and not
 * those of the task's other producers.
 */
export function producerReads(plan: TilePlan, task: TaskRef, producerId: string): Map<number, boolean> {
  const supply = taskSupplyOf(plan, task);
  const group = supply.producerGroups.find((g) => g.tensorId === producerId);
  const producer = plan.families.get(producerId);
  if (!group || !producer) return new Map();
  return new Map(
    producerPage(plan, supply, producerId, 0, group.count)
      .map((p) => [tileOrdinal(producer, p.task.coord), p.definite] as const)
  );
}
