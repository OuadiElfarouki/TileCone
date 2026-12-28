import type { Node, ResolvedGraph } from "../core/graph";

/** A named set of operations, listed together in the sidebar. */
export type OperationGroup = {
  name: string;
  /** Members in topological order. */
  nodeIds: readonly string[];
  collapsed: boolean;
};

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

/**
 * Why `nodeIds` cannot form one group on its own, or null. A group is connected
 * through tensors among its members, and no operation outside it lies on a path
 * between two members, so the list can show it as one block in a valid order.
 */
function groupProblem(graph: ResolvedGraph, nodeIds: readonly string[]): string | null {
  const byId = new Map(graph.topo.map((node) => [node.id, node]));
  const members = new Set(nodeIds);
  if (members.size < 2) return "Select at least two operations to group.";
  if (members.size !== nodeIds.length || nodeIds.some((id) => !byId.has(id))) return "Select the operations again.";

  // An outside operation that a member feeds and that feeds a member sits between them.
  const below = reach(byId, members, (node) => successors(graph, node));
  const above = reach(byId, members, (node) => predecessors(graph, node));
  const between = graph.topo.filter((node) => !members.has(node.id) && below.has(node.id) && above.has(node.id));
  if (between.length) {
    const names = between.slice(0, 4).map((node) => operationName(graph, node)).join(", ");
    const more = between.length > 4 ? `, and ${between.length - 4} more` : "";
    return between.length === 1
      ? `${names} lies between the selected operations. Select it too.`
      : `${names}${more} lie between the selected operations. Select them too.`;
  }

  // Sharing a graph input does not connect two operations: only a tensor one
  // member produces and another consumes does.
  const linked = reach(byId, [nodeIds[0]], (node) =>
    [...successors(graph, node), ...predecessors(graph, node)].filter((id) => members.has(id)));
  if ([...members].some((id) => id !== nodeIds[0] && !linked.has(id)))
    return "These operations are independent. Select operations connected through their tensors.";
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

/** The groups, in order, that fit `graph` on their own and beside those kept before them. */
export function fittingOperationGroups(graph: ResolvedGraph, groups: readonly OperationGroup[]): OperationGroup[] {
  const kept: OperationGroup[] = [];
  for (const group of groups) {
    if (groupProblem(graph, group.nodeIds)) continue;
    const next = { ...group, nodeIds: inTopoOrder(graph, group.nodeIds) };
    if (operationListOrder(graph, [...kept, next])) kept.push(next);
  }
  return kept;
}

export const operationGroupsFit = (graph: ResolvedGraph, groups: readonly OperationGroup[]): boolean =>
  fittingOperationGroups(graph, groups).length === groups.length;

/** Whether `nodeIds` can become a new group beside `groups`, and why not. */
export function operationGroupSelection(
  graph: ResolvedGraph, groups: readonly OperationGroup[], nodeIds: readonly string[]
): { nodeIds: readonly string[]; reason: string | null } {
  const reject = (reason: string) => ({ nodeIds: [], reason });
  const selected = new Set(nodeIds);
  const taken = groups.find((group) => group.nodeIds.some((id) => selected.has(id)));
  if (taken && selected.size >= 2) return reject(`Groups hold operations only. Ungroup "${taken.name}" first.`);
  const problem = groupProblem(graph, nodeIds);
  if (problem) return reject(problem);
  const members = inTopoOrder(graph, nodeIds);
  if (!operationListOrder(graph, [...groups, { name: "", nodeIds: members, collapsed: false }]))
    return reject("This selection and an existing group feed each other, so the list cannot show each as one block.");
  return { nodeIds: members, reason: null };
}

/** The default name of a new group: the lowest "Group N" not in use. */
export function nextGroupName(groups: readonly OperationGroup[]): string {
  const used = new Set(groups.map((group) => group.name));
  let n = 1;
  while (used.has(`Group ${n}`)) n++;
  return `Group ${n}`;
}

/** Whether two group lists name the same sets, disclosure aside (it is not undone). */
export const sameGroupEdits = (a: readonly OperationGroup[], b: readonly OperationGroup[]): boolean =>
  a === b || (a.length === b.length && a.every((group, i) =>
    group.name === b[i].name && group.nodeIds.length === b[i].nodeIds.length &&
    group.nodeIds.every((id, j) => id === b[i].nodeIds[j])));

/** `groups` with the disclosure of the matching groups in `current`. */
export const withDisclosure = (groups: readonly OperationGroup[], current: readonly OperationGroup[]): readonly OperationGroup[] => {
  const collapsed = new Map(current.map((group) => [group.nodeIds[0], group.collapsed]));
  return groups.map((group) => collapsed.has(group.nodeIds[0]) ? { ...group, collapsed: collapsed.get(group.nodeIds[0])! } : group);
};
