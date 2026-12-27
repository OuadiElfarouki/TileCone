/** The structural placement of a graph. Apart from `graph-scene.ts` because it
 * brings in Dagre, which only the analysis Worker needs: the page draws from the
 * finished placement. */
import dagre from "dagre";
import type { ResolvedGraph, ResolvedTensor } from "../../core/graph";
import { opCallLabel } from "../../core/ops/index";
import { operandPosition } from "../../core/ops/kinds";
import type { Rect } from "./graph-geometry";
import type { BaseGraphLayout, GraphLink, PlacedGraphNode } from "./graph-scene";

export type TensorMeasure = (tensor: ResolvedTensor) => Pick<Rect, "w" | "h"> & { port?: Rect };

/**
 * Run structural graph layout exactly once for a resolved graph and a tensor
 * measurement policy. Query results, highlighting, viewport state, and user
 * offsets are deliberately absent from this contract.
 */
export function buildBaseGraphLayout(
  resolved: ResolvedGraph,
  measureTensor: TensorMeasure
): BaseGraphLayout {
  const graph = new dagre.graphlib.Graph();
  graph.setGraph({ rankdir: "LR", nodesep: 26, ranksep: 46, marginx: 20, marginy: 20 });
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
    nodes,
    links,
    width: bounds.width ?? 800,
    height: bounds.height ?? 600,
  };
}
