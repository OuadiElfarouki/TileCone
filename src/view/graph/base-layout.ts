/** The structural placement of a graph. Apart from `graph-scene.ts` because it
 * brings in Dagre, which only the analysis Worker needs: the page draws from the
 * finished placement. */
import dagre from "dagre";
import type { Node, ResolvedGraph, ResolvedTensor } from "../../core/graph";
import { opCallLabel } from "../../core/ops/index";
import { operandPosition } from "../../core/ops/kinds";
import type { Rect } from "./graph-geometry";
import { foldedCalls, foldTargets, mainCall, wholeFolds } from "./folds";
import type { Arrangement, BaseGraphLayout, GraphLink, LayoutDirection, PlacedGraphNode } from "./graph-scene";
import { fittedTransform } from "./viewport";

export type TensorMeasure = (tensor: ResolvedTensor) => Pick<Rect, "w" | "h"> & { port?: Rect };

/**
 * The canvas a direction is chosen for: the room between the bars at 1440x900 with
 * both panels open. It is fixed, so a graph has one layout whatever the window and
 * the panels do.
 */
const REFERENCE_CANVAS = { width: 810, height: 781 };
/** A graph that fits this well left to right is not laid out the other way. */
const READABLE_FIT = 0.75;
/** How much larger a graph has to fit top to bottom to be laid out that way. */
const DOWN_GAIN = 1.15;

/** Between ranks (`ranksep`) and between neighbours in one (`nodesep`). Top to
 * bottom, a card's zoomed-out name and shape need room above it and beside it. */
const SPACING = {
  LR: { nodesep: 26, ranksep: 46 },
  TB: { nodesep: 80, ranksep: 40 },
};

const fit = ({ width, height }: BaseGraphLayout): number =>
  fittedTransform({ left: 0, top: 0, width, height }, REFERENCE_CANVAS).k;

/** A graph that fits at this scale or better is drawn whole. */
const FOLD_BELOW = 0.5;

/**
 * Run structural graph layout for a resolved graph and a tensor measurement
 * policy, in `arrangement` or, without one, in the direction that fits better and
 * folded only when the whole graph would be too small to read. Query results,
 * highlighting, viewport state, and user offsets are deliberately absent from
 * this contract.
 */
export function buildBaseGraphLayout(
  resolved: ResolvedGraph,
  measureTensor: TensorMeasure,
  arrangement?: Arrangement
): BaseGraphLayout {
  if (arrangement)
    return layoutAlong(resolved, measureTensor, arrangement.direction, wholeFolds(resolved, arrangement.folded));
  const foldable = [...foldTargets(resolved).keys()];
  const whole = layoutFitting(resolved, measureTensor, []);
  return fit(whole) >= FOLD_BELOW || !foldable.length ? whole : layoutFitting(resolved, measureTensor, foldable);
}

function layoutFitting(
  resolved: ResolvedGraph,
  measureTensor: TensorMeasure,
  folded: readonly string[]
): BaseGraphLayout {
  const across = layoutAlong(resolved, measureTensor, "LR", folded);
  if (fit(across) >= READABLE_FIT) return across;
  const down = layoutAlong(resolved, measureTensor, "TB", folded);
  return fit(down) >= DOWN_GAIN * fit(across) ? down : across;
}

/** What an operation node says. A folded one counts the calls it hides. */
export function operationText(calls: readonly Node[]): string {
  return calls.length > 1 ? `${opCallLabel(mainCall(calls))} +${calls.length - 1}` : opCallLabel(calls[0]);
}

function layoutAlong(
  resolved: ResolvedGraph,
  measureTensor: TensorMeasure,
  direction: LayoutDirection,
  folded: readonly string[]
): BaseGraphLayout {
  const graph = new dagre.graphlib.Graph();
  graph.setGraph({ rankdir: direction, ...SPACING[direction], marginx: 20, marginy: 20 });
  graph.setDefaultEdgeLabel(() => ({}));

  const hidden = new Set(folded);
  const groups = foldedCalls(resolved, hidden);
  const ports = new Map<string, Rect>();
  for (const tensor of Object.values(resolved.tensors)) {
    if (hidden.has(tensor.id)) continue;
    const { w, h, port } = measureTensor(tensor);
    graph.setNode(`t:${tensor.id}`, { width: w, height: h });
    if (port) ports.set(`t:${tensor.id}`, port);
  }
  const drawnAs = new Map<string, string>();
  for (const [id, calls] of groups) {
    for (const call of calls) drawnAs.set(call.id, id);
    graph.setNode(`n:${id}`, {
      width: Math.max(64, operationText(calls).length * 8 + 22),
      height: 30,
    });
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
  for (const node of resolved.nodes) {
    const opId = drawnAs.get(node.id)!, op = `n:${opId}`;
    node.inputs.forEach((tensorId, slot) => {
      if (hidden.has(tensorId)) return;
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
    if (!placed) continue;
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
    });
  }

  const bounds = graph.graph();
  return {
    direction,
    folded,
    nodes,
    links,
    width: bounds.width ?? 800,
    height: bounds.height ?? 600,
  };
}
