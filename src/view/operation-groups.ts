import type { Node, ResolvedGraph } from "../core/graph";
import { foldsWithinGroups } from "./graph/collapse";
import { foldedCalls, foldTargets } from "./graph/folds";

/** A named set of operations, listed together in the sidebar. */
export type OperationGroup = {
  name: string;
  /** Members in topological order. */
  nodeIds: readonly string[];
  collapsed: boolean;
};

/** The operations of one submodule of a captured PyTorch module, each named by the tensor it produces. */
export type ModulePart = { name: string; operations: readonly string[] };

/** One sidebar entry: an ungrouped operation, or a group with its members. */
export type OperationListEntry =
  | { kind: "operation"; node: Node }
  | { kind: "group"; group: OperationGroup; nodes: Node[] };

export function isOperationGroups(value: unknown): value is readonly OperationGroup[] {
  return Array.isArray(value) && value.every((group: unknown) => {
    if (!group || typeof group !== "object") return false;
    const { name, nodeIds, collapsed } = group as Partial<OperationGroup>;
    return typeof name === "string" && !!name.trim() &&
      Array.isArray(nodeIds) && nodeIds.length >= 2 &&
      nodeIds.every((id: unknown) => typeof id === "string" && !!id) &&
      typeof collapsed === "boolean";
  });
}

export function isModulePart(value: unknown): value is ModulePart {
  if (!value || typeof value !== "object") return false;
  const { name, operations } = value as Partial<ModulePart>;
  return typeof name === "string" && !!name.trim() &&
    Array.isArray(operations) && operations.every((tensor: unknown) => typeof tensor === "string");
}

const successors = (graph: ResolvedGraph, node: Node): string[] =>
  node.outputs.flatMap((tensor) => (graph.consumers[tensor] ?? []).map((use) => use.nodeId));

const predecessors = (graph: ResolvedGraph, node: Node): string[] =>
  node.inputs.flatMap((tensor) => {
    const producer = graph.tensors[tensor]?.producer;
    return producer ? [producer.nodeId] : [];
  });

/** Every operation reachable from `start` along `next`, `start` excluded. */
function reach(byId: Map<string, Node>, start: Iterable<string>, next: (node: Node) => string[]): Set<string> {
  const seen = new Set<string>();
  const pending = [...start].flatMap((id) => next(byId.get(id)!));
  while (pending.length) {
    const id = pending.pop()!;
    if (seen.has(id)) continue;
    seen.add(id);
    pending.push(...next(byId.get(id)!));
  }
  return seen;
}

const operationName = (graph: ResolvedGraph, node: Node) =>
  node.outputs.map((tensor) => graph.tensors[tensor].name).join(", ");

/** The operations outside `members` that a member feeds and that feed a member, in graph order. */
function outsideBetween(graph: ResolvedGraph, byId: Map<string, Node>, members: ReadonlySet<string>): Node[] {
  const below = reach(byId, members, (node) => successors(graph, node));
  const above = reach(byId, members, (node) => predecessors(graph, node));
  return graph.topo.filter((node) => !members.has(node.id) && below.has(node.id) && above.has(node.id));
}

/**
 * `from`, `to` and every operation on a path from one to the other, either way
 * round, in graph order: what a Shift-click marks. From a stage's first operation
 * to its last this is the whole stage, which a range of list rows is not, since
 * the list interleaves independent branches. Two independent operations have
 * nothing between them. Each end is a unit, so its operations are searched from
 * together: a search per pair takes seconds between two large folded groups.
 */
export function operationsBetween(graph: ResolvedGraph, from: readonly string[], to: readonly string[]): string[] {
  const byId = new Map(graph.topo.map((node) => [node.id, node]));
  const [a, b] = [from, to].map((ids) => ids.filter((id) => byId.has(id)));
  const [belowA, belowB] = [a, b].map((ids) => reach(byId, ids, (node) => successors(graph, node)));
  const [aboveA, aboveB] = [a, b].map((ids) => reach(byId, ids, (node) => predecessors(graph, node)));
  const ends = new Set([...a, ...b]);
  return graph.topo.map((node) => node.id).filter((id) =>
    ends.has(id) || (belowA.has(id) && aboveB.has(id)) || (belowB.has(id) && aboveA.has(id)));
}

type GroupProblem = { message: string; between: string[] };

/**
 * Why `nodeIds` cannot form one group on its own, or null. A group is connected
 * through tensors among its members, and no operation outside it lies on a path
 * between two members, so the list can show it as one block in a valid order.
 * `between` names those operations, so the canvas can point at them.
 */
function groupProblem(graph: ResolvedGraph, nodeIds: readonly string[]): GroupProblem | null {
  const members = new Set(nodeIds);
  const plain = (message: string) => ({ message, between: [] });
  if (members.size < 2) return plain("Select at least two operations to group.");
  const byId = new Map(graph.topo.map((node) => [node.id, node]));
  if (members.size !== nodeIds.length || nodeIds.some((id) => !byId.has(id))) return plain("Select the operations again.");

  // An outside operation that a member feeds and that feeds a member sits between them.
  const between = outsideBetween(graph, byId, members);
  if (between.length) {
    const names = between.slice(0, 4).map((node) => operationName(graph, node)).join(", ");
    const more = between.length > 4 ? `, and ${between.length - 4} more` : "";
    return {
      message: between.length === 1
        ? `${names} lies between the selected operations. Select it too.`
        : `${names}${more} lie between the selected operations. Select them too.`,
      between: between.map((node) => node.id),
    };
  }

  // Sharing a graph input does not connect two operations: only a tensor one
  // member produces and another consumes does.
  const linked = reach(byId, [nodeIds[0]], (node) =>
    [...successors(graph, node), ...predecessors(graph, node)].filter((id) => members.has(id)));
  if ([...members].some((id) => id !== nodeIds[0] && !linked.has(id)))
    return plain("These operations are independent. Select operations connected through their tensors.");
  return null;
}

/**
 * The sidebar order: topological, with each group's members listed together,
 * placed by its earliest member where dependencies allow. Null when the groups
 * feed each other, so that no order keeps every group in one block.
 */
export function operationListOrder(graph: ResolvedGraph, groups: readonly OperationGroup[]): OperationListEntry[] | null {
  const position = new Map(graph.topo.map((node, index) => [node.id, index]));
  const unitOf = new Map<string, number>();
  const units: { group: OperationGroup | null; nodes: Node[] }[] = [];
  for (const group of groups) {
    for (const id of group.nodeIds) {
      if (!position.has(id) || unitOf.has(id)) return null;
      unitOf.set(id, units.length);
    }
    units.push({ group, nodes: [] });
  }
  for (const node of graph.topo) {
    if (!unitOf.has(node.id)) {
      unitOf.set(node.id, units.length);
      units.push({ group: null, nodes: [] });
    }
    units[unitOf.get(node.id)!].nodes.push(node);
  }

  const after = units.map(() => new Set<number>());
  const waiting = units.map(() => 0);
  for (const node of graph.topo)
    for (const id of successors(graph, node)) {
      const from = unitOf.get(node.id)!, to = unitOf.get(id)!;
      if (from !== to && !after[from].has(to)) { after[from].add(to); waiting[to]++; }
    }

  const first = (unit: number) => position.get(units[unit].nodes[0].id)!;
  const ready = units.flatMap((_, unit) => (waiting[unit] ? [] : [unit]));
  const entries: OperationListEntry[] = [];
  while (ready.length) {
    ready.sort((a, b) => first(b) - first(a));
    const unit = ready.pop()!;
    const { group, nodes } = units[unit];
    entries.push(group ? { kind: "group", group, nodes } : { kind: "operation", node: nodes[0] });
    for (const next of after[unit]) if (!--waiting[next]) ready.push(next);
  }
  return entries.length === units.length ? entries : null;
}

const inTopoOrder = (graph: ResolvedGraph, nodeIds: Iterable<string>): string[] => {
  const position = new Map(graph.topo.map((node, index) => [node.id, index]));
  return [...nodeIds].sort((a, b) => (position.get(a) ?? -1) - (position.get(b) ?? -1));
};

/**
 * The groups, in order, that fit `graph` on their own and beside those kept before them.
 * Every group passes here before it enters the state, so that `isOperationGroups` accepts
 * it from a saved workspace: a name is trimmed, and a group without one is left out.
 */
export function fittingOperationGroups(graph: ResolvedGraph, groups: readonly OperationGroup[]): OperationGroup[] {
  const kept: OperationGroup[] = [];
  for (const group of groups) {
    const name = group.name.trim();
    if (!name || groupProblem(graph, group.nodeIds)) continue;
    const next = { ...group, name, nodeIds: inTopoOrder(graph, group.nodeIds) };
    if (operationListOrder(graph, [...kept, next])) kept.push(next);
  }
  return kept;
}

export const operationGroupsFit = (graph: ResolvedGraph, groups: readonly OperationGroup[]): boolean =>
  fittingOperationGroups(graph, groups).length === groups.length;

/** Whether `nodeIds` can become a new group beside `groups`, and why not;
 * `between` holds the operations in the way when that is the reason.
 * `drawnFolds` are the folds the canvas draws: operations they would draw as
 * one node inside the group's frame do not form a group, wherever they are
 * selected, so the list and the canvas give the same answer. */
export function operationGroupSelection(
  graph: ResolvedGraph, groups: readonly OperationGroup[], nodeIds: readonly string[],
  drawnFolds: readonly string[] = []
): { nodeIds: readonly string[]; reason: string | null; between: readonly string[] } {
  const reject = (reason: string, between: readonly string[] = []) => ({ nodeIds: [], reason, between });
  const selected = new Set(nodeIds);
  const taken = groups.find((group) => group.nodeIds.some((id) => selected.has(id)));
  if (taken && selected.size >= 2) return reject(`Groups hold operations only. Ungroup "${taken.name}" first.`);
  const problem = groupProblem(graph, nodeIds);
  if (problem) return reject(problem.message, problem.between);
  const members = inTopoOrder(graph, nodeIds);
  if (drawnAsOneNode(graph, groups, members, drawnFolds))
    return reject("These operations are drawn as one node, which a group would only frame. Unfold the layout to group them.");
  if (!operationListOrder(graph, [...groups, { name: "", nodeIds: members, collapsed: false }]))
    return reject("This selection and an existing group feed each other, so the list cannot show each as one block.");
  return { nodeIds: members, reason: null, between: [] };
}

/** Whether `members`, made a group, would be drawn as a single node: the folds
 * kept inside the new group join all of them. */
function drawnAsOneNode(
  graph: ResolvedGraph, groups: readonly OperationGroup[], members: readonly string[], drawnFolds: readonly string[]
): boolean {
  if (!drawnFolds.length) return false;
  const folds = foldsWithinGroups(graph, drawnFolds, [...groups, { nodeIds: members }]);
  const drawnAs = new Map<string, string>();
  for (const [drawn, calls] of foldedCalls(graph, new Set(folds))) for (const call of calls) drawnAs.set(call.id, drawn);
  return new Set(members.map((id) => drawnAs.get(id) ?? id)).size === 1;
}

/**
 * The groups that a captured module's submodules form. One that this graph draws as
 * a single node anyway, such as a linear layer with its bias, needs no group, and
 * one whose operations form no group, such as two independent results, is left out:
 * its operations stay listed on their own.
 */
export function moduleGroups(graph: ResolvedGraph, parts: readonly ModulePart[], collapsed: boolean): OperationGroup[] {
  const foldable = [...foldTargets(graph).keys()];
  return fittingOperationGroups(graph, parts.flatMap(({ name, operations }) => {
    const nodeIds = operations.flatMap((tensor) => graph.tensors[tensor]?.producer?.nodeId ?? []);
    return nodeIds.length < operations.length || drawnAsOneNode(graph, [], nodeIds, foldable) ? [] : [{ name, nodeIds, collapsed }];
  }));
}

/** The default name of a new group: the lowest "Group N" not in use. */
export function nextGroupName(groups: readonly OperationGroup[]): string {
  const used = new Set(groups.map((group) => group.name));
  let n = 1;
  while (used.has(`Group ${n}`)) n++;
  return `Group ${n}`;
}

/** Whether the selected group `key` is missing from `groups`. */
export const selectedGroupGone = (key: string | null, groups: readonly OperationGroup[]): boolean =>
  key !== null && !groups.some((group) => group.nodeIds[0] === key);
