import type { ResolvedGraph } from "../core/graph";
import { operationsBetween, type OperationGroup } from "./operation-groups";

/**
 * The operations the reader has marked to group, shared by the Operations list
 * and the canvas. Marks are separate from the probe (`selectedOp`): marking never
 * moves a tile. `anchor` is where a Shift-click range starts; `seed` is what a
 * plain click last probed, which the first Ctrl/Cmd-click after it also marks, as
 * file managers and layer panels do. Both are the whole unit clicked: a fold
 * node's operations, a folded group's members, or one operation row, so a range
 * from a fold starts from all of it as often as it is reshaped. The seed holds only
 * while the probe is in it (`liveSeed`), so a dismissed probe is not marked later;
 * an anchor that a plain click set goes with it. An anchor that marking set stays
 * when Escape clears the marks, so a Shift-click can rebuild the range.
 */
export type OperationMarks = {
  ids: readonly string[];
  anchor: readonly string[] | null;
  seed: readonly string[] | null;
};

export const NO_MARKS: OperationMarks = { ids: [], anchor: null, seed: null };

const union = (a: readonly string[], b: readonly string[]): string[] =>
  [...a, ...b.filter((id) => !a.includes(id))];

/**
 * A marked operation inside a folded group stands for the whole group: the group
 * is drawn as one node and listed as one header, so marking part of it could not
 * be shown. Ranges and rectangles are widened to whole folded groups.
 */
export function wholeFoldedGroups(ids: readonly string[], groups: readonly OperationGroup[]): string[] {
  const picked = new Set(ids);
  const widened = [...ids];
  for (const group of groups)
    if (group.collapsed && group.nodeIds.some((id) => picked.has(id)))
      for (const id of group.nodeIds) if (!picked.has(id)) { picked.add(id); widened.push(id); }
  return widened;
}

/** A plain click on a unit: it probes the unit, marks nothing, and clears the marks. */
export const seededMarks = (unit: readonly string[]): OperationMarks =>
  unit.length ? { ids: [], anchor: [...unit], seed: [...unit] } : NO_MARKS;

/** The marks with their seed only while the probe is one of its operations, and
 * the anchor the seed's plain click set dropped with it. */
export function liveSeed(marks: OperationMarks, probe: string | null): OperationMarks {
  const seed = marks.seed;
  if (seed === null || (probe !== null && seed.includes(probe))) return marks;
  const fromSeed = marks.anchor !== null && marks.anchor.length === seed.length &&
    marks.anchor.every((id, index) => id === seed[index]);
  return { ...marks, anchor: fromSeed ? null : marks.anchor, seed: null };
}

/**
 * Ctrl/Cmd-click on a unit: an operation row, or every operation a canvas node
 * stands for. A unit all marked is unmarked; otherwise all of it is marked. The
 * first mark after a plain click also takes in the plain-clicked operation.
 */
export function toggledMarks(graph: ResolvedGraph, marks: OperationMarks, unit: readonly string[]): OperationMarks {
  const known = new Set(graph.topo.map((node) => node.id));
  const ids = unit.filter((id) => known.has(id));
  if (!ids.length) return marks;
  const anchor = ids;
  if (ids.every((id) => marks.ids.includes(id)))
    return { ids: marks.ids.filter((id) => !ids.includes(id)), anchor, seed: null };
  const seed = marks.seed?.filter((id) => known.has(id) && !ids.includes(id)) ?? [];
  const start = !marks.ids.length && seed.length ? seed : marks.ids;
  return { ids: union(start, ids), anchor, seed: null };
}

/**
 * Shift-click on a unit: the operations on a path between the anchor and the
 * unit (`operationsBetween`), widened to whole folded groups. With `add`
 * (Ctrl/Cmd held too) they join the marks; otherwise they replace them. The
 * anchor stays, so successive Shift-clicks reshape the range from one start, a
 * whole fold when that is what was clicked.
 */
export function rangeMarks(
  graph: ResolvedGraph, groups: readonly OperationGroup[], marks: OperationMarks,
  unit: readonly string[], add: boolean
): OperationMarks {
  if (!unit.length) return marks;
  const anchor = marks.anchor ?? [...unit];
  const range = unit.reduce<string[]>((acc, id) =>
    anchor.reduce((within, start) => union(within, operationsBetween(graph, start, id)), acc), []);
  const widened = wholeFoldedGroups(union(range, unit), groups);
  return { ids: add ? union(marks.ids, widened) : widened, anchor, seed: null };
}

/** A rectangle's operations: they replace the marks, or join them with `add`. */
export function rectangleMarks(
  groups: readonly OperationGroup[], marks: OperationMarks, ids: readonly string[], add: boolean
): OperationMarks {
  const widened = wholeFoldedGroups(ids, groups);
  return { ids: add ? union(marks.ids, widened) : widened, anchor: widened.length ? [widened[0]] : marks.anchor, seed: null };
}

/** The marks without `ids`: what folding a group, which hides its rows, leaves. */
export function marksWithout(marks: OperationMarks, ids: readonly string[]): OperationMarks {
  const gone = new Set(ids);
  const seedGone = marks.seed?.some((id) => gone.has(id)) ?? false;
  const anchorGone = marks.anchor?.some((id) => gone.has(id)) ?? false;
  if (!marks.ids.some((id) => gone.has(id)) && !anchorGone && !seedGone) return marks;
  return {
    ids: marks.ids.filter((id) => !gone.has(id)),
    anchor: anchorGone ? null : marks.anchor,
    seed: seedGone ? null : marks.seed,
  };
}

/** How much of a unit is marked: a canvas node shows all, some or none. */
export function unitMark(marks: OperationMarks, unit: readonly string[]): "all" | "some" | "none" {
  const count = unit.filter((id) => marks.ids.includes(id)).length;
  return count === 0 ? "none" : count === unit.length ? "all" : "some";
}
