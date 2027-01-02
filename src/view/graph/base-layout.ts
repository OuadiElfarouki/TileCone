/** The structural placement of a graph. Apart from `graph-scene.ts` because it
 * brings in Dagre, which only the analysis Worker needs: the page draws from the
 * finished placement. */
import dagre from "dagre";
import type { Node, ResolvedGraph, ResolvedTensor } from "../../core/graph";
import { opCallLabel } from "../../core/ops/index";
import { operandPosition } from "../../core/ops/kinds";
import { RANK_GAP, type Rect } from "./graph-geometry";
import { foldedCalls, foldTargets, mainCall } from "./folds";
import type {
  Arrangement, BaseGraphLayout, DrawnArrangement, FramedGroup, GraphLink, GroupFrame, LayoutDirection, PlacedGraphNode,
} from "./graph-scene";
import { type CollapsedGroup, foldsWithinGroups, groupHiddenTensors, groupNodeId } from "./collapse";
import { FOLD_BELOW, referenceFit as fit, READABLE_FIT } from "./viewport";

export type TensorMeasure = (tensor: ResolvedTensor) => Pick<Rect, "w" | "h"> & { port?: Rect };
/** The size of a card depends on what else is drawn (`drawingScale`). */
export type DrawingMeasure = (folded: readonly string[], collapsed: readonly CollapsedGroup[]) => TensorMeasure;
/** A placement, before the scale its cards were measured at is noted on it. */
export type Placement = Omit<BaseGraphLayout, "scale">;

/** How much larger a graph has to fit top to bottom to be laid out that way. */
const DOWN_GAIN = 1.15;

/** Between ranks (`ranksep`) and between neighbours in one (`nodesep`). Top to
 * bottom, a card's zoomed-out name and shape need room above it and beside it. */
const SPACING = {
  LR: { nodesep: 26, ranksep: RANK_GAP.LR },
  TB: { nodesep: 80, ranksep: RANK_GAP.TB },
};

/**
 * Run structural graph layout for a resolved graph and a tensor measurement
 * policy, in `arrangement` or, without one, in the direction that fits better and
 * folded only when the whole graph would be too small to read. Query results,
 * highlighting, viewport state, and user offsets are deliberately absent from
 * this contract.
 */
export function buildBaseGraphLayout(
  resolved: ResolvedGraph,
  measureFor: DrawingMeasure,
  arrangement?: Arrangement | DrawnArrangement
): Placement {
  if (arrangement) {
    const collapsed = "collapsed" in arrangement ? arrangement.collapsed : [];
    const framed = "framed" in arrangement ? arrangement.framed ?? [] : [];
    return layoutAlong(resolved, measureFor, arrangement.direction,
      foldsWithinGroups(resolved, arrangement.folded, [...collapsed, ...framed]), collapsed, framed);
  }
  const foldable = [...foldTargets(resolved).keys()];
  // Placing a long graph whole takes most of the time of opening it, and would only show that it must fold.
  const { across, down } = leastExtents(resolved, measureFor([], []));
  if (foldable.length && fit({ width: across, height: 1 }) < FOLD_BELOW && fit({ width: 1, height: down }) < FOLD_BELOW)
    return layoutFitting(resolved, measureFor, foldable);
  const whole = layoutFitting(resolved, measureFor, []);
  return fit(whole) >= FOLD_BELOW || !foldable.length ? whole : layoutFitting(resolved, measureFor, foldable);
}

/**
 * How wide the unfolded graph is at least, left to right, and how high, top to bottom. Every
 * node of a path has a rank of its own, so the sizes along the longest path add up; the room
 * between ranks is left out.
 * @internal Exported for tests.
 */
export function leastExtents(resolved: ResolvedGraph, measure: TensorMeasure): { across: number; down: number } {
  const along = (sizeOf: (size: Pick<Rect, "w" | "h">) => number): number => {
    const upTo = new Map<string, number>();
    const own = (id: string) => sizeOf(measure(resolved.tensors[id]));
    const at = (id: string) => upTo.get(id) ?? own(id);
    for (const node of resolved.topo) {
      const before = Math.max(0, ...node.inputs.map(at)) + sizeOf(operationSize([node]));
      for (const id of node.outputs) upTo.set(id, before + own(id));
    }
    return Math.max(0, ...Object.keys(resolved.tensors).map(at));
  };
  return { across: along(({ w }) => w), down: along(({ h }) => h) };
}

function layoutFitting(
  resolved: ResolvedGraph,
  measureFor: DrawingMeasure,
  folded: readonly string[]
): Placement {
  const across = layoutAlong(resolved, measureFor, "LR", folded);
  if (fit(across) >= READABLE_FIT) return across;
  const down = layoutAlong(resolved, measureFor, "TB", folded);
  return fit(down) >= DOWN_GAIN * fit(across) ? down : across;
}

/** What an operation node says. A folded one counts the calls it hides. */
export function operationText(calls: readonly Node[]): string {
  return calls.length > 1 ? `${opCallLabel(mainCall(calls))} +${calls.length - 1}` : opCallLabel(calls[0]);
}

const operationSize = (calls: readonly Node[]) => ({ w: Math.max(64, operationText(calls).length * 8 + 22), h: 30 });

/** A collapsed group's node holds its name and its operation count on two lines. */
export const GROUP_NODE_HEIGHT = 44;
/** Wide enough for the name and for the longest count line the node can show:
 * at most every tensor it hides is active, so the line fits whatever is selected. */
export const groupNodeWidth = (group: Pick<CollapsedGroup, "name" | "nodeIds">, hidden: number): number =>
  Math.min(260, Math.max(96, group.name.length * 8 + 26,
    `${group.nodeIds.length} ops${hidden ? ` · ${hidden} hidden active` : ""}`.length * 6.5 + 26));

function layoutAlong(
  resolved: ResolvedGraph,
  measureFor: DrawingMeasure,
  direction: LayoutDirection,
  folded: readonly string[],
  collapsed: readonly CollapsedGroup[] = [],
  framed: readonly FramedGroup[] = []
): Placement {
  /* An unfolded group is a Dagre cluster, so its members are placed together and
     no other node lands among them; its frame is then drawn around them. */
  const graph = new dagre.graphlib.Graph({ compound: framed.length > 0 });
  graph.setGraph({ rankdir: direction, ...SPACING[direction], marginx: 20, marginy: 20 });
  graph.setDefaultEdgeLabel(() => ({}));

  /* `folded` keeps the folds whose chain lies within one group or none. A collapsed
     group then takes all of its members into one node, whatever folds lie inside. */
  const hidden = new Set(folded);
  const groupOf = new Map<string, CollapsedGroup>();
  const hiddenBy = new Map<string, string[]>();
  const targets = collapsed.length || framed.length ? foldTargets(resolved) : new Map<string, string>();
  for (const group of collapsed) {
    for (const id of group.nodeIds) groupOf.set(id, group);
    const inside = groupHiddenTensors(resolved, group.nodeIds, targets);
    hiddenBy.set(group.key, inside);
    for (const tensor of inside) hidden.add(tensor);
  }
  const folds = foldedCalls(resolved, new Set(folded));
  const drawnAs = new Map<string, string>();
  for (const [id, calls] of folds) for (const call of calls) drawnAs.set(call.id, id);
  for (const [id, group] of groupOf) drawnAs.set(id, groupNodeId(group.key));
  const groups = new Map<string, Node[]>();
  for (const node of resolved.topo) {
    const id = drawnAs.get(node.id)!;
    groups.set(id, [...(groups.get(id) ?? []), node]);
  }

  const ports = new Map<string, Rect>(), measureTensor = measureFor(folded, collapsed);
  for (const tensor of Object.values(resolved.tensors)) {
    if (hidden.has(tensor.id)) continue;
    const { w, h, port } = measureTensor(tensor);
    graph.setNode(`t:${tensor.id}`, { width: w, height: h });
    if (port) ports.set(`t:${tensor.id}`, port);
  }
  for (const [id, calls] of groups) {
    const group = groupOf.get(calls[0].id);
    const { w, h } = group ? { w: groupNodeWidth(group, hiddenBy.get(group.key)!.length), h: GROUP_NODE_HEIGHT } : operationSize(calls);
    graph.setNode(`n:${id}`, { width: w, height: h });
  }

  const frames: GroupFrame[] = [];
  for (const group of framed) {
    const cluster = `frame:${group.key}`;
    graph.setNode(cluster, {});
    const nodes: string[] = [];
    const members = new Set(group.nodeIds);
    for (const id of groups.keys())
      if (members.has(groups.get(id)![0].id)) nodes.push(`n:${id}`);
    for (const tensor of groupHiddenTensors(resolved, group.nodeIds, targets))
      if (!hidden.has(tensor)) nodes.push(`t:${tensor}`);
    for (const node of nodes) graph.setParent(node, cluster);
    frames.push({ key: group.key, nodes });
  }

  /** Which operand of the drawn operation a tensor is. One entering through a
   * folded transpose takes the place of the transpose. */
  const operandSlot = (node: Node, slot: number): number | undefined => {
    if (node.inputs.length > 1) return operandPosition(node.attrs.numbers, slot);
    const [output] = node.outputs;
    if (!hidden.has(output)) return undefined;
    const reader = resolved.consumers[output][0];
    return operandSlot(resolved.nodes.find((candidate) => candidate.id === reader.nodeId)!, reader.slot);
  };
  // Dagre keys edges by endpoint pair, so repeated operands such as
  // `matmul(X, X)` collapse inside its graph. Render links are kept apart, from the
  // ordered operand lists: layout needs connectivity, rendering needs arity.
  const links: GraphLink[] = [];
  const linked = new Set<string>();
  for (const node of resolved.nodes) {
    const opId = drawnAs.get(node.id)!, op = `n:${opId}`;
    const inGroup = groupOf.has(node.id);
    node.inputs.forEach((tensorId, slot) => {
      if (hidden.has(tensorId)) return;
      if (inGroup) {
        // A drawn tensor that a member produces and another member reads would be
        // an edge from the group back into it; one link per tensor enters the group.
        const producer = resolved.tensors[tensorId].producer?.nodeId;
        if ((producer && drawnAs.get(producer) === opId) || linked.has(`${tensorId}>${opId}`)) return;
        linked.add(`${tensorId}>${opId}`);
        graph.setEdge(`t:${tensorId}`, op);
        links.push({ from: `t:${tensorId}`, to: op, tensorId, opId });
        return;
      }
      const operand = operandSlot(node, slot);
      graph.setEdge(`t:${tensorId}`, op);
      links.push({ from: `t:${tensorId}`, to: op, tensorId, opId,
        ...(operand === undefined ? {} : { operandSlot: operand }) });
    });
    for (const tensorId of node.outputs) {
      if (hidden.has(tensorId)) continue;
      graph.setEdge(op, `t:${tensorId}`);
      links.push({ from: op, to: `t:${tensorId}`, tensorId, opId });
    }
  }

  dagre.layout(graph);
  const nodes: PlacedGraphNode[] = [];
  for (const id of graph.nodes()) {
    const placed = graph.node(id);
    if (!placed || id.startsWith("frame:")) continue;
    const calls = groups.get(id.slice(2));
    nodes.push({
      id: id.slice(2),
      kind: id.startsWith("t:") ? "tensor" : "op",
      x: placed.x - placed.width / 2,
      y: placed.y - placed.height / 2,
      w: placed.width,
      h: placed.height,
      ...(ports.has(id) ? { port: ports.get(id) } : {}),
      ...(id.startsWith("n:") && calls && calls.length > 1 ? { calls: calls.map((call) => call.id) } : {}),
      ...(id.startsWith("n:") && calls && groupOf.has(calls[0].id)
        ? { group: groupOf.get(calls[0].id)!.key, hidden: hiddenBy.get(groupOf.get(calls[0].id)!.key)! } : {}),
    });
  }

  const bounds = graph.graph();
  return {
    direction,
    folded,
    collapsed,
    ...(framed.length ? { framed, frames } : {}),
    nodes,
    links,
    width: bounds.width ?? 800,
    height: bounds.height ?? 600,
  };
}
