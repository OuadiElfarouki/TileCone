/** The structural placement of a graph. Apart from `graph-scene.ts` because it
 * brings in Dagre, which only the analysis Worker needs: the page draws from the
 * finished placement. */
import dagre from "dagre";
import type { ResolvedGraph, ResolvedTensor } from "../../core/graph";
import { opCallLabel } from "../../core/ops/index";
import { operandPosition } from "../../core/ops/kinds";
import type { Rect } from "./graph-geometry";
import type { BaseGraphLayout, GraphLink, LayoutDirection, PlacedGraphNode } from "./graph-scene";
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

/**
 * Run structural graph layout for a resolved graph and a tensor measurement
 * policy, in `direction` or, without one, in the direction that fits better.
 * Query results, highlighting, viewport state, and user offsets are deliberately
 * absent from this contract.
 */
export function buildBaseGraphLayout(
  resolved: ResolvedGraph,
  measureTensor: TensorMeasure,
  direction?: LayoutDirection
): BaseGraphLayout {
  if (direction) return layoutAlong(resolved, measureTensor, direction);
  const across = layoutAlong(resolved, measureTensor, "LR");
  if (fit(across) >= READABLE_FIT) return across;
  const down = layoutAlong(resolved, measureTensor, "TB");
  return fit(down) >= DOWN_GAIN * fit(across) ? down : across;
}

function layoutAlong(
  resolved: ResolvedGraph,
  measureTensor: TensorMeasure,
  direction: LayoutDirection
): BaseGraphLayout {
  const graph = new dagre.graphlib.Graph();
  graph.setGraph({ rankdir: direction, ...SPACING[direction], marginx: 20, marginy: 20 });
  graph.setDefaultEdgeLabel(() => ({}));

  const ports = new Map<string, Rect>();
  for (const tensor of Object.values(resolved.tensors)) {
    const { w, h, port } = measureTensor(tensor);
    graph.setNode(`t:${tensor.id}`, { width: w, height: h });
    if (port) ports.set(`t:${tensor.id}`, port);
  }
  for (const node of resolved.nodes) {
    const label = opCallLabel(node);
    graph.setNode(`n:${node.id}`, {
      width: Math.max(64, label.length * 8 + 22),
      height: 30,
    });
    for (const tensorId of node.inputs) graph.setEdge(`t:${tensorId}`, `n:${node.id}`);
    for (const tensorId of node.outputs) graph.setEdge(`n:${node.id}`, `t:${tensorId}`);
  }

  dagre.layout(graph);
  const nodes: PlacedGraphNode[] = [];
  for (const id of graph.nodes()) {
    const placed = graph.node(id);
    if (!placed) continue;
    nodes.push({
      id: id.slice(2),
      kind: id.startsWith("t:") ? "tensor" : "op",
      x: placed.x - placed.width / 2,
      y: placed.y - placed.height / 2,
      w: placed.width,
      h: placed.height,
      ...(ports.has(id) ? { port: ports.get(id) } : {}),
    });
  }

  // Dagre keys edges by endpoint pair, so repeated operands such as
  // `matmul(X, X)` collapse inside its graph. Rebuild the render links from the
  // ordered operand lists: layout needs connectivity, rendering needs arity.
  const links: GraphLink[] = [];
  for (const node of resolved.nodes) {
    node.inputs.forEach((tensorId, slot) =>
      links.push({
        from: `t:${tensorId}`,
        to: `n:${node.id}`,
        tensorId,
        opId: node.id,
        ...(node.inputs.length > 1 ? { operandSlot: operandPosition(node.attrs.numbers, slot) } : {}),
      })
    );
    for (const tensorId of node.outputs)
      links.push({
        from: `n:${node.id}`,
        to: `t:${tensorId}`,
        tensorId,
        opId: node.id,
      });
  }

  const bounds = graph.graph();
  return {
    direction,
    nodes,
    links,
    width: bounds.width ?? 800,
    height: bounds.height ?? 600,
  };
}
