import { compareText } from "./order";
import { ResolvedGraph, shapesOf } from "./graph";
import { getOp } from "./ops/index";
import { OpCtx, OpSpec } from "./ops/types";
import type { Limits } from "./ops/limits";
import { Box, Region, canonicalize, isEmpty, sortRegion, union } from "./region";

export type Selection = { tensorId: string; region: Region };

export type TensorResult = {
  region: Region;
  /** Operations on the shortest path of links from a seed (0 = the seed
   * itself). `core/reach.ts` gives the longest path and the path count. */
  depth: number;
};

/**
 * One operand slot through which a cone carried a non-empty region, from the
 * tensor nearer the seed (`from`) to the one further along (`to`). `outSlot`
 * indexes the node's outputs and `inSlot` its inputs, whatever the direction,
 * so `matmul(X, X)` gives two links from its output to `X`.
 *
 * `exact` says the link certainly exists: the region it carried was exact.
 * A link carried by a widened region may exist only because of the widening.
 * A link the true cone has is never missing, as a region is never a subset.
 */
export type Link = {
  node: string;
  outSlot: number;
  inSlot: number;
  from: string;
  to: string;
  /** The node's operation declares `movesData`: it does no arithmetic. */
  movesData: boolean;
  exact: boolean;
};

export type PropResult = {
  direction: "backward" | "forward";
  /**
   * The seed. On a merged result this is the first contributing propagation's
   * seed and nothing more - `roots` is the field that stays true after a merge,
   * and anything asking "was this tensor selected?" must use that one.
   */
  selection: Selection;
  /** Every tensor this cone was seeded from: one entry per propagation merged. */
  roots: string[];
  tensors: Map<string, TensorResult>;
  /** Every link the cone carried a region through, in walk order. */
  links: Link[];
  /** all inexactness reasons encountered anywhere */
  reasons: string[];
};

type PropagationStep = {
  nodeId: string;
  spec: OpSpec;
  ctx: OpCtx;
  fromIds: string[];
  toIds: string[];
};

type NodeContext = { spec: OpSpec; ctx: OpCtx };

type PropagationPlan = {
  backward: PropagationStep[];
  forward: PropagationStep[];
  context: ReadonlyMap<string, NodeContext>;
};

/** Resolve operation dispatch and shape context once per compiled graph.
 * Interactive selection, per-box attribution, contribution probes, and reuse
 * sampling all execute the same graph repeatedly; none should rebuild this
 * immutable node context for every probe. */
const planMemo = new WeakMap<ResolvedGraph, PropagationPlan>();

function propagationPlan(graph: ResolvedGraph, limits?: Limits): PropagationPlan {
  // Only the default plan is memoized. Custom limits come from tests driving
  // the conservative branches, and caching one graph's plan under whichever
  // limits happened to be asked for first would hand the next caller a context
  // built for someone else's thresholds.
  const cached = limits ? undefined : planMemo.get(graph);
  if (cached) return cached;
  const context = new Map<string, NodeContext>();
  for (const node of graph.topo) {
    context.set(node.id, {
      spec: getOp(node.op)!,
      ctx: {
        inShapes: shapesOf(graph, node.inputs),
        outShapes: shapesOf(graph, node.outputs),
        attrs: node.attrs,
        ...(limits ? { limits } : {}),
      },
    });
  }
  const steps = (direction: "backward" | "forward") => {
    const nodes = direction === "backward" ? [...graph.topo].reverse() : graph.topo;
    return nodes.map((node): PropagationStep => ({
      nodeId: node.id,
      ...context.get(node.id)!,
      fromIds: direction === "backward" ? node.outputs : node.inputs,
      toIds: direction === "backward" ? node.inputs : node.outputs,
    }));
  };
  const plan = { backward: steps("backward"), forward: steps("forward"), context };
  if (!limits) planMemo.set(graph, plan);
  return plan;
}

/**
 * A node's operation and shape context under the default limits, from the
 * same per-graph memo propagation uses. Sharing it keeps the shape arrays one
 * object per node, which is what the operations' own caches key on.
 */
export function nodeContext(graph: ResolvedGraph, nodeId: string): NodeContext {
  const found = propagationPlan(graph).context.get(nodeId);
  if (!found) throw new Error(`unknown node "${nodeId}"`);
  return found;
}

/**
 * The region a bounded cone carries into one frontier tensor through one
 * operand slot. Backward, `slot` indexes the inputs of `node`; forward, its
 * outputs.
 */
export type Crossing = { node: string; slot: number; tensorId: string; region: Region };

/** No tensor blocked: the walk every transitive cone takes. */
const OPEN: ReadonlySet<string> = new Set();

/**
 * The one traversal behind both kinds of cone.
 *
 * A `blocked` tensor may still be reached - its region is recorded like any
 * other - but it is never read as a source, so no dependency path continues
 * through it. Blocking is applied here rather than in `propagationPlan`, which
 * is memoized per graph and must stay the same plan for every caller.
 */
function walk(
  graph: ResolvedGraph,
  sel: Selection,
  dir: "backward" | "forward",
  limits: Limits | undefined,
  blocked: ReadonlySet<string>
): { tensors: Map<string, TensorResult>; reasons: string[]; crossings: Crossing[]; links: Link[] } {
  if (!graph.tensors[sel.tensorId]) throw new Error(`unknown tensor "${sel.tensorId}"`);
  const acc = new Map<string, TensorResult>();
  const crossings: Crossing[] = [];
  const links: Link[] = [];
  const seed = canonicalize(sel.region);
  acc.set(sel.tensorId, { region: seed, depth: 0 });

  for (const { nodeId, spec, ctx, fromIds, toIds } of propagationPlan(graph, limits)[dir]) {
    // Most nodes in a wide graph may be unrelated to this seed. Test reachability
    // before allocating pending regions; structural context is already cached.
    const sources = fromIds.map((id) => (blocked.has(id) ? undefined : acc.get(id)));
    if (!sources.some((src) => src && !isEmpty(src.region))) continue;

    // Union of contributions per destination tensor, canonicalized ONCE per node.
    const pending: { boxes: Box[]; exact: boolean; reasons: Set<string>; depth: number }[] = toIds.map(() => ({
      boxes: [],
      exact: true,
      reasons: new Set(),
      depth: Infinity,
    }));
    const carried: Link[] = [];
    let touched = false;

    for (let slot = 0; slot < sources.length; slot++) {
      const src = sources[slot];
      if (!src || isEmpty(src.region)) continue;
      touched = true;
      // What this source slot carries to each destination slot, to know which
      // of them it actually reaches: a link is a slot pair that carried elements.
      const reached = toIds.map(() => ({ any: false, exact: false }));
      for (const b of src.region.boxes) {
        const results: Region[] =
          dir === "backward" ? spec.backward(slot, b, ctx) : spec.forward(slot, b, ctx);
        results.forEach((r, ti) => {
          pending[ti].boxes.push(...r.boxes);
          // Inexactness flows through: a superset selection yields superset deps.
          if (!r.exact || !src.region.exact) pending[ti].exact = false;
          r.reasons.forEach((x) => pending[ti].reasons.add(x));
          src.region.reasons.forEach((x) => pending[ti].reasons.add(x));
          if (!isEmpty(r)) {
            reached[ti].any = true;
            // One exact, non-empty answer from an exact source proves the link.
            if (r.exact && src.region.exact) reached[ti].exact = true;
          }
        });
      }
      reached.forEach((got, ti) => {
        if (!got.any) return;
        pending[ti].depth = Math.min(pending[ti].depth, src.depth + 1);
        carried.push({
          node: nodeId,
          outSlot: dir === "backward" ? slot : ti,
          inSlot: dir === "backward" ? ti : slot,
          from: fromIds[slot],
          to: toIds[ti],
          movesData: spec.movesData === true,
          exact: got.exact,
        });
      });
    }
    if (!touched) continue;
    links.push(...carried);

    toIds.forEach((id, ti) => {
      const p = pending[ti];
      if (p.boxes.length === 0) return;
      const r = canonicalize({ boxes: p.boxes, exact: p.exact, reasons: [...p.reasons] });
      if (isEmpty(r)) return;
      if (blocked.has(id)) crossings.push({ node: nodeId, slot: ti, tensorId: id, region: sortRegion(r) });
      const prev = acc.get(id);
      const next: TensorResult = prev
        ? { region: union(prev.region, r), depth: Math.min(prev.depth, p.depth) }
        : { region: r, depth: p.depth };
      acc.set(id, next);
    });
  }

  const reasons = new Set<string>();
  for (const [id, tr] of acc) {
    acc.set(id, { region: sortRegion(tr.region), depth: tr.depth });
    tr.region.reasons.forEach((r) => reasons.add(r));
  }
  crossings.sort(
    (a, b) =>
      compareText(a.tensorId, b.tensorId) || compareText(a.node, b.node) || a.slot - b.slot
  );
  return { tensors: acc, reasons: [...reasons].sort(), crossings, links };
}

function propagate(
  graph: ResolvedGraph,
  sel: Selection,
  dir: "backward" | "forward",
  limits?: Limits
): PropResult {
  const { tensors, reasons, links } = walk(graph, sel, dir, limits, OPEN);
  return { direction: dir, selection: sel, roots: [sel.tensorId], tensors, links, reasons };
}

/**
 * A cone stopped at a frontier: what one stage demands of its boundary, rather
 * than everything the seed transitively reaches.
 *
 * It relates the seed to the elements joined to it by a dependency path whose
 * *interior* avoids the frontier. The endpoints of a path - the seed, and the
 * tensor a region is reported on - may lie on it. So a frontier tensor is
 * reached and carries its demand, but nothing is followed through it, and a
 * tensor also reachable around the frontier keeps exactly the part that route
 * supplies.
 *
 * Deliberately not a `PropResult`. Every consumer of that type - metrics,
 * notes, contribution, input sharing, the canvas - reads absence as "no
 * dependency" and treats a tensor without a producer as a graph input. A cone
 * that stops early breaks both readings: graph inputs past the frontier are
 * missing, and the frontier tensors that stand in for them have producers.
 * Handed to `computeMetrics`, it would understate input bytes while presenting
 * the result as a bound. The two records differ in shape so the compiler, not
 * a runtime check, keeps them apart.
 */
export type BoundedCone = {
  direction: "backward" | "forward";
  seed: Selection;
  /** The frontier as requested: sorted, each tensor once. */
  frontier: string[];
  /**
   * The frontier tensors this cone reached, other than its seed: where its
   * demand lands on the boundary. Sorted.
   */
  stoppedAt: string[];
  /**
   * One entry per operand slot through which the cone reaches a frontier
   * tensor, sorted by tensor, node and slot. A tensor read through two slots
   * has two entries, and the union of a tensor's entries is its region in
   * `tensors`.
   */
  crossings: Crossing[];
  tensors: Map<string, TensorResult>;
  reasons: string[];
};

/**
 * Propagate from `seed`, stopping at every `frontier` tensor it reaches.
 *
 * The seed is never blocked, even when it is on the frontier, because it is
 * where every path starts rather than a point inside one. That is what lets a
 * single boundary serve both directions: a stage's inputs and outputs together
 * bound a backward walk from one of its outputs and a forward walk from one of
 * its inputs, with no need to say which side the seed is on.
 *
 * The frontier is trusted here: `executeBoundedQuery` is the checked entry
 * point and refuses a frontier naming a tensor the graph does not have.
 */
export function propagateWithin(
  graph: ResolvedGraph,
  seed: Selection,
  direction: "backward" | "forward",
  frontier: readonly string[],
  limits?: Limits
): BoundedCone {
  const stop = [...new Set(frontier)].sort();
  const blocked = new Set(stop.filter((id) => id !== seed.tensorId));
  const { tensors, reasons, crossings } = walk(graph, seed, direction, limits, blocked);
  return {
    direction,
    seed,
    frontier: stop,
    stoppedAt: stop.filter((id) => blocked.has(id) && tensors.has(id)),
    crossings,
    tensors,
    reasons,
  };
}

export function propagateBackward(
  graph: ResolvedGraph,
  sel: Selection,
  limits?: Limits
): PropResult {
  return propagate(graph, sel, "backward", limits);
}

export function propagateForward(
  graph: ResolvedGraph,
  sel: Selection,
  limits?: Limits
): PropResult {
  return propagate(graph, sel, "forward", limits);
}

/**
 * Combine cones seeded from different tensors into one readout.
 *
 * A cone is a per-tensor region, so combining is a per-tensor union - the same
 * operation the propagator already performs when two paths reconverge on one
 * tensor, applied one level up. Depth is the shortest hop to *any* seed, which
 * keeps the dim-by-distance rendering monotone: a tensor two hops from one
 * selection and one hop from another reads as one hop, because it is.
 *
 * Union never under-approximates, so the merged region is a valid dependency
 * claim whenever every input was, and inexactness propagates through
 * `union`'s own `exact` handling rather than being reasoned about again here.
 *
 * Links are unioned the same way: a slot pair that carried elements for one
 * seed carried them for the merge, and it certainly exists if any part says so.
 */
export function mergeProps(parts: PropResult[]): PropResult | null {
  if (parts.length === 0) return null;
  if (parts.length === 1) return parts[0];
  const tensors = new Map<string, TensorResult>();
  for (const part of parts)
    for (const [id, tr] of part.tensors) {
      const prev = tensors.get(id);
      tensors.set(
        id,
        prev
          ? { region: union(prev.region, tr.region), depth: Math.min(prev.depth, tr.depth) }
          : tr
      );
    }
  const reasons = new Set<string>();
  for (const [id, tr] of tensors) {
    tensors.set(id, { region: sortRegion(tr.region), depth: tr.depth });
    tr.region.reasons.forEach((r) => reasons.add(r));
  }
  const roots: string[] = [];
  for (const part of parts) for (const r of part.roots) if (!roots.includes(r)) roots.push(r);
  const links = new Map<string, Link>();
  for (const part of parts)
    for (const link of part.links) {
      const key = `${link.node}\u0000${link.outSlot}\u0000${link.inSlot}`;
      const prev = links.get(key);
      links.set(key, prev && !prev.exact && link.exact ? link : prev ?? link);
    }
  return {
    direction: parts[0].direction,
    selection: parts[0].selection,
    roots,
    tensors,
    links: [...links.values()],
    reasons: [...reasons].sort(),
  };
}
