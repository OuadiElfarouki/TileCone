/**
 * What the canvas shows of the operation marks: which operations each drawn node
 * stands for, and what the marks would take in or run into as a group.
 *
 * The marks themselves are operation ids (`view/operation-marks.ts`); a node is
 * marked when the operations it stands for are.
 */
import type { ResolvedGraph } from "../../core/graph";
import { operationGroupSelection, type OperationGroup } from "../operation-groups";
import { groupHiddenTensors } from "./collapse";
import { operationsInRect } from "./frames";
import type { Rect } from "./graph-geometry";
import type { PlacedGraphNode } from "./graph-scene";
import { unitMark, type OperationMarks } from "../operation-marks";

/** The operations a drawn operation node stands for: a folded group's members,
 * a fold node's calls, or the operation itself. */
export function nodeUnit(
  node: { id: string; calls?: readonly string[]; group?: string }, groups: readonly OperationGroup[]
): readonly string[] {
  if (node.group !== undefined)
    return groups.find((group) => group.nodeIds[0] === node.group)?.nodeIds ?? node.calls ?? [];
  return node.calls ?? [node.id];
}

/**
 * What the marks would do as a group, for the canvas to show before the reader
 * acts. `folds` are the tensors that folding the group would hide: the group the
 * marks can form, or the unfolded group whose members they are exactly, which is
 * what Fold on canvas would fold. `between` are the operations outside the marks
 * that lie on a path between two of them, when that is why they cannot form one.
 */
export type MarkPreview = { folds: ReadonlySet<string>; between: ReadonlySet<string> };

export const NO_PREVIEW: MarkPreview = { folds: new Set(), between: new Set() };

export function markPreview(
  graph: ResolvedGraph, groups: readonly OperationGroup[], ids: readonly string[], drawnFolds: readonly string[] = []
): MarkPreview {
  if (!ids.length) return NO_PREVIEW;
  const selection = operationGroupSelection(graph, groups, ids, drawnFolds);
  const marked = new Set(ids);
  const whole = groups.find((group) => !group.collapsed &&
    group.nodeIds.length === marked.size && group.nodeIds.every((id) => marked.has(id)));
  const members = selection.reason ? whole?.nodeIds : selection.nodeIds;
  return {
    folds: new Set(members ? groupHiddenTensors(graph, members) : []),
    between: new Set(selection.between),
  };
}

/** Whether a node standing for `unit` holds an operation in the way. */
export const unitInTheWay = (unit: readonly string[], between: ReadonlySet<string>): boolean =>
  unit.some((id) => between.has(id));

const sceneKey = (node: PlacedGraphNode): string => `${node.kind === "tensor" ? "t" : "n"}:${node.id}`;

/**
 * What a move of the marked set carries, as scene keys: every node whose
 * operations are all marked, and the tensors the preview shows folding the marks
 * would hide (`folds`), so the set moves as the group it would make.
 */
export function markedSetKeys(
  nodes: readonly PlacedGraphNode[], groups: readonly OperationGroup[], marks: OperationMarks, folds: ReadonlySet<string>
): string[] {
  return nodes.filter((node) => node.kind === "op"
    ? unitMark(marks, nodeUnit(node, groups)) === "all"
    : folds.has(node.id)).map(sceneKey);
}

/** The operations a marking rectangle takes in: every one the nodes it touches stand for. */
export function operationsTouched(
  nodes: readonly PlacedGraphNode[], groups: readonly OperationGroup[], rect: Rect
): string[] {
  return [...new Set(operationsInRect(nodes, rect).flatMap((node) => nodeUnit(node, groups)))];
}
