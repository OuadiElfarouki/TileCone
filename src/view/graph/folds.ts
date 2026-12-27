/**
 * Which tensors a long graph may hide, and the operation each is hidden in.
 *
 * A fold is a matter of the picture alone: the card of a tensor with one reader is
 * left out and its producer is drawn as one node with that reader. The graph, its
 * regions, costs and plans never see it.
 */
import type { Node, ResolvedGraph } from "../../core/graph";

const CONTRACTIONS: ReadonlySet<string> = new Set(["einsum", "matmul", "linear"]);
const isTranspose = (node: Node): boolean => node.op === "permute_dims";
const isView = (node: Node): boolean => isTranspose(node) || node.op === "reshape";
const isContraction = (node: Node): boolean => CONTRACTIONS.has(node.op) && node.inputs.length === 2;

function swapsLastTwo(node: Node): boolean {
  if (!isTranspose(node)) return false;
  const perm = node.attrs.perm as number[], last = perm.length - 1;
  return last >= 1 &&
    perm.every((axis, at) => axis === (at === last ? last - 1 : at === last - 1 ? last : at));
}

/**
 * Every tensor that can fold, with the operation it folds into:
 * - a computed tensor read only by a reshape or a transpose, into that view, so the
 *   last tensor of a chain stays visible;
 * - the product before a bias, and the bias, into the addition;
 * - a transpose of the last two axes read only by a contraction, into the
 *   contraction. Its source then stays visible.
 */
export function foldTargets(graph: ResolvedGraph): Map<string, string> {
  const byId = new Map(graph.nodes.map((node) => [node.id, node]));
  const producer = (id: string): Node | undefined => {
    const made = graph.tensors[id].producer;
    return made && byId.get(made.nodeId);
  };
  /** The one operation reading a tensor once, when there is just one. */
  const onlyReader = (id: string): Node | undefined => {
    const readers = graph.consumers[id] ?? [];
    return readers.length === 1 ? byId.get(readers[0].nodeId) : undefined;
  };
  const contracted = (id: string): boolean => {
    const reader = onlyReader(id);
    return !!reader && isContraction(reader);
  };
  const targets = new Map<string, string>();
  for (const node of graph.topo) {
    if (node.outputs.length !== 1) continue;
    const [output] = node.outputs, reader = onlyReader(output);
    if (reader && swapsLastTwo(node) && isContraction(reader)) targets.set(output, reader.id);
    else if (reader && isView(reader) &&
      // The source of a transpose that folds into its contraction stays visible.
      !(swapsLastTwo(reader) && contracted(reader.outputs[0])))
      targets.set(output, reader.id);
    if (node.op !== "elementwise" || node.attrs.fn !== "add" || node.inputs.length !== 2) continue;
    for (const [product, bias] of [node.inputs, [...node.inputs].reverse()]) {
      const made = producer(product);
      if (made && isContraction(made) && !producer(bias) && graph.tensors[bias].resolved.length === 1 &&
          onlyReader(product) && onlyReader(bias)) {
        targets.set(product, node.id);
        targets.set(bias, node.id);
      }
    }
  }
  return targets;
}

/** The operations drawn as one node, keyed by the last of them, for the tensors in `folded`. */
export function foldedCalls(graph: ResolvedGraph, folded: ReadonlySet<string>): Map<string, Node[]> {
  const targets = foldTargets(graph);
  const drawnAs = new Map<string, string>();
  for (const node of [...graph.topo].reverse()) {
    const into = node.outputs.length === 1 && folded.has(node.outputs[0]) ? targets.get(node.outputs[0]) : undefined;
    drawnAs.set(node.id, into === undefined ? node.id : drawnAs.get(into)!);
  }
  const calls = new Map<string, Node[]>();
  for (const node of graph.topo) {
    const id = drawnAs.get(node.id)!;
    calls.set(id, [...(calls.get(id) ?? []), node]);
  }
  return calls;
}

/** The call that names a folded node: what it computes, rather than how it is viewed. */
export const mainCall = (calls: readonly Node[]): Node => calls.find((node) => !isView(node)) ?? calls[0];

/** `ids` without the ones that cannot fold, in graph order. A product and its bias fold
 * together or not at all: with one of them drawn, the addition would lose its other
 * operand or be named after a call that no longer is in it. */
export function wholeFolds(graph: ResolvedGraph, ids: Iterable<string>): string[] {
  const targets = foldTargets(graph), wanted = new Set(ids);
  const split = new Set([...targets].filter(([id]) => !wanted.has(id)).map(([, into]) => into));
  const isAddition = new Set(graph.nodes.filter((node) => node.op === "elementwise").map((node) => node.id));
  return [...targets].filter(([id, into]) => wanted.has(id) && !(isAddition.has(into) && split.has(into))).map(([id]) => id);
}

/** The folded tensors the canvas hides. One that has a tile, that the plan tiles or that
 * the plan's picture reaches is shown, and is hidden again once that ends. */
export const hiddenTensors = (
  graph: ResolvedGraph, folded: readonly string[], tiled: readonly string[],
  planTiles: Readonly<Record<string, unknown>>, reached: ReadonlySet<string>
): string[] => wholeFolds(graph, folded.filter((id) => !tiled.includes(id) && !planTiles[id] && !reached.has(id)));
