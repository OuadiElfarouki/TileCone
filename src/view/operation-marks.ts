import type { ResolvedGraph } from "../core/graph";
import { operationsBetween, type OperationGroup } from "./operation-groups";

/**
 * The operations the reader has marked to group, shared by the Operations list
 * and the canvas. Marks are separate from the probe (`selectedOp`): marking never
 * moves a tile. `anchor` is where a Shift-click range starts; `seed` is the
 * operation a plain click last probed, which the first Ctrl/Cmd-click after it
 * also marks, as file managers and layer panels do.
 */
export type OperationMarks = {
  ids: readonly string[];
  anchor: string | null;
  seed: string | null;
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

/** A plain click: it probes `id`, marks nothing, and clears the marks. */
export const seededMarks = (id: string): OperationMarks => ({ ids: [], anchor: id, seed: id });

/**
 * Ctrl/Cmd-click on a unit: an operation row, or every operation a canvas node
 * stands for. A unit all marked is unmarked; otherwise all of it is marked. The
 * first mark after a plain click also takes in the plain-clicked operation.
 */
export function toggledMarks(graph: ResolvedGraph, marks: OperationMarks, unit: readonly string[]): OperationMarks {
  const known = new Set(graph.topo.map((node) => node.id));
  const ids = unit.filter((id) => known.has(id));
  if (!ids.length) return marks;
  const anchor = ids[0];
  if (ids.every((id) => marks.ids.includes(id)))
    return { ids: marks.ids.filter((id) => !ids.includes(id)), anchor, seed: null };
  const seed = marks.seed;
  const start = !marks.ids.length && seed !== null && known.has(seed) && !ids.includes(seed) ? [seed] : marks.ids;
  return { ids: union(start, ids), anchor, seed: null };
}

/**
 * Shift-click on a unit: the operations on a path between the anchor and the
 * unit (`operationsBetween`), widened to whole folded groups. With `add`
 * (Ctrl/Cmd held too) they join the marks; otherwise they replace them. The
 * anchor stays, so successive Shift-clicks reshape the range from one start.
 */
export function rangeMarks(
  graph: ResolvedGraph, groups: readonly OperationGroup[], marks: OperationMarks,
  unit: readonly string[], add: boolean
): OperationMarks {
  if (!unit.length) return marks;
  const anchor = marks.anchor ?? unit[0];
  const range = unit.reduce<string[]>((acc, id) => union(acc, operationsBetween(graph, anchor, id)), []);
  const widened = wholeFoldedGroups(union(range, unit), groups);
  return { ids: add ? union(marks.ids, widened) : widened, anchor, seed: null };
}

/** A rectangle's operations: they replace the marks, or join them with `add`. */
export function rectangleMarks(
  groups: readonly OperationGroup[], marks: OperationMarks, ids: readonly string[], add: boolean
): OperationMarks {
  const widened = wholeFoldedGroups(ids, groups);
  return { ids: add ? union(marks.ids, widened) : widened, anchor: widened[0] ?? marks.anchor, seed: null };
}

/** The marks without `ids`: what folding a group, which hides its rows, leaves. */
export function marksWithout(marks: OperationMarks, ids: readonly string[]): OperationMarks {
  const gone = new Set(ids);
  if (!marks.ids.some((id) => gone.has(id)) && !gone.has(marks.anchor ?? "") && !gone.has(marks.seed ?? "")) return marks;
  return {
    ids: marks.ids.filter((id) => !gone.has(id)),
    anchor: marks.anchor !== null && gone.has(marks.anchor) ? null : marks.anchor,
    seed: marks.seed !== null && gone.has(marks.seed) ? null : marks.seed,
  };
}

/** How much of a unit is marked: a canvas node shows all, some or none. */
export function unitMark(marks: OperationMarks, unit: readonly string[]): "all" | "some" | "none" {
  const count = unit.filter((id) => marks.ids.includes(id)).length;
  return count === 0 ? "none" : count === unit.length ? "all" : "some";
}
