/**
 * How a collapsed operation group is drawn: one node standing for its operations,
 * hiding the tensors that exist only inside it.
 *
 * Like folding, this is a matter of the picture alone. The graph, its regions,
 * costs and plans never see it; the node says what it hides instead.
 */
import type { ResolvedGraph } from "../../core/graph";
import { foldTargets, wholeFolds } from "./folds";

/** A collapsed group as the layout receives it. `key` is the group's first member. */
export type CollapsedGroup = { key: string; name: string; nodeIds: readonly string[] };

/** The id of the node a collapsed group is drawn as. It cannot be an operation's id,
 * so offsets and focus requests for the group and for its first member stay apart. */
export const groupNodeId = (key: string): string => `group:${key}`;
export const isGroupNodeId = (id: string): boolean => id.startsWith("group:");

/**
 * The tensors a collapsed group hides:
 * - one produced by a member and read only by members (a tensor read outside, or
 *   none at all as a graph output, stays drawn);
 * - a single-use bias whose addition and product are members, under the fold rule.
 * Graph inputs and parameters stay drawn: which weights feed a stage is worth seeing.
 */
export function groupHiddenTensors(
  graph: ResolvedGraph, nodeIds: readonly string[], targets: ReadonlyMap<string, string> = foldTargets(graph)
): string[] {
  const members = new Set(nodeIds);
  const hidden = new Set<string>();
  for (const node of graph.topo) {
    if (!members.has(node.id)) continue;
    for (const tensor of node.outputs) {
      const readers = graph.consumers[tensor] ?? [];
      if (readers.length && readers.every((use) => members.has(use.nodeId))) hidden.add(tensor);
    }
  }
  for (const [tensor, into] of targets)
    if (!graph.tensors[tensor].producer && members.has(into)) {
      // A bias folds with its product; both have to be inside for the pair to be.
      const product = graph.nodes.find((node) => node.id === into)!.inputs.find((input) => input !== tensor);
      if (product && hidden.has(product)) hidden.add(tensor);
    }
  // In graph order, each once.
  const ordered = new Set<string>();
  for (const node of graph.topo)
    for (const tensor of [...node.inputs, ...node.outputs]) if (hidden.has(tensor)) ordered.add(tensor);
  return [...ordered];
}

/**
 * `folded` without the folds that cross a group's boundary. A fold draws a tensor's
 * producer inside the operation that reads it; across a boundary that would draw an
 * operation inside a group it is not a member of, or a member outside its group.
 * Every group counts here, collapsed or not, so expanding a group does not change
 * how the folds around it are drawn.
 */
export function foldsWithinGroups(
  graph: ResolvedGraph, folded: readonly string[], groups: readonly { nodeIds: readonly string[] }[]
): string[] {
  const regionOf = new Map<string, number>();
  groups.forEach((group, index) => { for (const id of group.nodeIds) regionOf.set(id, index); });
  const targets = foldTargets(graph);
  const region = (nodeId: string) => regionOf.get(nodeId) ?? -1;
  return wholeFolds(graph, folded.filter((tensor) => {
    const into = targets.get(tensor);
    if (into === undefined) return false;
    // A bias has no producer: it belongs wherever its addition is.
    const producer = graph.tensors[tensor].producer?.nodeId ?? into;
    return region(producer) === region(into);
  }));
}

/**
 * The folds the canvas draws: `foldsWithinGroups`, less the tensors a folded group
 * hides. A folded group's node stands for all its members whatever folds lie
 * inside it, so such a fold changes nothing drawn; leaving it out keeps a picture
 * that is the same from counting as a new layout when a tensor inside the group
 * becomes needed or stops being needed. The stored folds keep it for unfolding.
 */
export function drawnFoldsOf(
  graph: ResolvedGraph, folded: readonly string[], groups: readonly { nodeIds: readonly string[]; collapsed?: boolean }[]
): string[] {
  const within = foldsWithinGroups(graph, folded, groups);
  const folds = groups.filter((group) => group.collapsed);
  if (!folds.length) return within;
  const targets = foldTargets(graph);
  const concealed = new Set(folds.flatMap((group) => groupHiddenTensors(graph, group.nodeIds, targets)));
  return within.filter((tensor) => !concealed.has(tensor));
}
