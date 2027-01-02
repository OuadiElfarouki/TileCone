import { compareText } from "./order";
import { ResolvedGraph, Tensor } from "./graph";
import { DTYPE_BYTES } from "./dtypes";
import { opLabel } from "./ops/index";
import { Layout, rowMajor } from "./ops/types";
import { nodeContext, PropResult } from "./propagate";
import { coneReach, Reach } from "./reach";
import { Region, count, formatBoxIndices, regionOverlap, sortedReasons } from "./region";
import { elementCount } from "./shapes";

export type TensorReadout = {
  tensorId: string;
  name: string;
  depth: number;
  /** The paths joining the tile to this tensor: shortest, longest, computing
   * operations on them, and how many (`core/reach.ts`). */
  reach: Reach;
  elements: number;
  totalElements: number;
  /** The byte count, an upper bound when the region is over-approximated. */
  byteFigure: Figure;
  boxCount: number;
  /** Elements this cone reads more than once, because two boxes share them.
   * `elements` already counts them once; this is the difference between that
   * and the sum of the listed boxes, so the slice expressions add up. */
  overlap: number;
  exact: boolean;
  reasons: readonly string[];
  isInput: boolean;
  /** Copyable `name[i, lo:hi]` lines, plus a trailing `#` comment when the
   * region is an over-approximation. The syntax is index notation both NumPy
   * and torch accept, so there is one list rather than one per framework. */
  sliceExprs: string[];
};

/**
 * What is known about a figure (SYSTEM.md section 8): `exact` is a count, `upper` "no more
 * than this", `lower` "at least this", `approximate` moved in an unknown direction, and
 * `unknown` has no number. `value` is `null` when unknown rather than a partial total,
 * because a reader would take a partial total for the answer.
 */
export type FigureStatus = "exact" | "upper" | "lower" | "approximate" | "unknown";

export type Figure =
  | { value: number; status: "exact" | "upper" | "lower" | "approximate"; reasons: string[] }
  | { value: null; status: "unknown"; reasons: string[] };

/** Combine directions for a sum; opposing bounds have no known direction. */
const sumStatus = (a: FigureStatus, b: FigureStatus): FigureStatus => {
  if (a === "unknown" || b === "unknown") return "unknown";
  if (a === "approximate" || b === "approximate") return "approximate";
  if (a === "exact") return b;
  if (b === "exact") return a;
  return a === b ? a : "approximate";
};

export function figure(value: number, status: FigureStatus, reasons: readonly string[] = []): Figure {
  const sorted = [...new Set(reasons)].sort();
  return status === "unknown"
    ? { value: null, status, reasons: sorted }
    : { value, status, reasons: sorted };
}

/** Sum two figures, keeping the weaker claim of the two. */
export function addFigures(a: Figure, b: Figure): Figure {
  const status = sumStatus(a.status, b.status);
  const reasons = [...a.reasons, ...b.reasons];
  if (status === "unknown" || a.value === null || b.value === null)
    return figure(0, "unknown", reasons);
  const value = a.value + b.value;
  if (Number.isInteger(a.value) && Number.isInteger(b.value) && !Number.isSafeInteger(value))
    return figure(0, "unknown", [...reasons, "figure exceeds safe integer range"]);
  return figure(value, status, reasons);
}

export const sumFigures = (figures: Figure[]): Figure =>
  figures.reduce(addFigures, figure(0, "exact"));

/**
 * The maximum of figures, keeping what the statuses can still say. The largest
 * of some upper bounds bounds the true maximum from above, and the largest of
 * some lower bounds bounds it from below; mixing the two, or any approximate
 * input, leaves no direction. An unknown input could be the maximum, so the
 * result is unknown.
 */
export function maxFigures(figures: readonly Figure[]): Figure {
  if (figures.length === 0) return figure(0, "exact");
  const reasons = figures.flatMap((f) => f.reasons);
  const statuses = new Set(figures.map((f) => f.status));
  if (statuses.has("unknown")) return figure(0, "unknown", reasons);
  const value = Math.max(...figures.map((f) => f.value as number));
  const status: FigureStatus =
    statuses.has("approximate") || (statuses.has("upper") && statuses.has("lower")) ? "approximate"
    : statuses.has("upper") ? "upper"
    : statuses.has("lower") ? "lower"
    : "exact";
  return figure(value, status, reasons);
}

/**
 * A ratio of two figures.
 *
 * Unknown whenever either side is, because a ratio of an unknown quantity is
 * not a smaller unknown. Otherwise `approximate` as soon as either side is
 * inexact: both moved, so the quotient has no direction, which is what the `~`
 * everywhere else in this app already means.
 */
export function ratioFigure(numerator: Figure, denominator: Figure): Figure {
  const reasons = [...numerator.reasons, ...denominator.reasons];
  if (numerator.value === null || denominator.value === null)
    return figure(0, "unknown", reasons);
  if (denominator.value === 0) return figure(0, numerator.status === "lower" ? "approximate" : numerator.status, reasons);
  const inexact = numerator.status !== "exact" || denominator.status !== "exact";
  return figure(numerator.value / denominator.value, inexact ? "approximate" : "exact", reasons);
}

/** `a - b`: subtracting a bound reverses its direction. */
export function differenceFigure(a: Figure, b: Figure): Figure {
  const reasons = [...a.reasons, ...b.reasons];
  if (a.value === null || b.value === null) return figure(0, "unknown", reasons);
  const reversed = b.status === "upper" ? "lower" : b.status === "lower" ? "upper" : b.status;
  return figure(a.value - b.value, sumStatus(a.status, reversed), reasons);
}

export type AggregateReadout = {
  /** Arithmetic over the cone, or `unknown` where a barrier is in it: a sum of upper bounds
   * and a barrier's zero bounds nothing in either direction. */
  flops: Figure;
  /** Distinct graph nodes whose arithmetic is absent from `flops`. */
  unknownOperations: number;
  /** The graph inputs' regions: tensors no operation produces. */
  inputBytes: Figure;
  /**
   * The regions of the produced tensors the tile needs computed along the way, apart from
   * the tile's own tensor and from views. A view (`layoutsOf`) shares its input's storage,
   * and the region it reads of that input is already counted there, so counting the view as
   * well would add bytes nothing holds: a transposed weight would double the weight, and a
   * broadcast bias would count at its broadcast size. The view keeps its cone row.
   */
  intermediateBytes: Figure;
  /** The region of the tile's own tensor, counted even when that tensor is a view, since it
   * is what the tile names. */
  outputBytes: Figure;
  tensors: TensorReadout[];
  /** Whether every figure above is exact; derived from the figures, never tracked beside
   * them, so the two cannot disagree. */
  exact: boolean;
  /** Why the totals are qualified, deduplicated across every figure. */
  reasons: string[];
};

/** One line per box, in the boxes' own terms. They may overlap: two operand
 * slots reading one tensor produce two bands that share a corner, and naming
 * the bands is the point. The element total is measured on the union, so it is
 * smaller than these lines summed whenever they do overlap. */
export function regionSliceExprs(name: string, r: Region): string[] {
  const lines = r.boxes.map((b) => `${name}[${formatBoxIndices(b)}]`);
  const suffix = r.exact ? [] : [`# over-approximation: ${r.reasons.join(", ")}`];
  return [...lines, ...suffix];
}

/**
 * The bytes `elements` of tensor `t` occupy, measured over a region with the
 * given precision: exact when the region is exact, otherwise an upper bound.
 */
export function byteFigure(
  t: Tensor,
  elements: number,
  region: Pick<Region, "exact" | "reasons">
): Figure {
  return asBytes(t, figure(elements, region.exact ? "exact" : "upper", region.reasons));
}

/** A figure counting elements of `t` as bytes, keeping its status; unknown,
 *  for `overflow`, past the safe integer range. */
export function asBytes(t: Tensor, f: Figure, overflow = "figure exceeds safe integer range"): Figure {
  if (f.value === null) return f;
  const bytes = f.value * DTYPE_BYTES[t.dtype];
  if (!Number.isSafeInteger(bytes)) return figure(0, "unknown", [...f.reasons, overflow]);
  return figure(bytes, f.status, f.reasons);
}

/**
 * What one cone touches, per tensor, ordered by distance from the seed. Direction-neutral:
 * the same measurement serves backward and forward cones, so `depth` is steps along the
 * cone, not steps upstream.
 */
export function coneReadout(graph: ResolvedGraph, prop: PropResult): TensorReadout[] {
  const tensors: TensorReadout[] = [];
  const reaches = coneReach(prop);
  for (const [tid, tr] of prop.tensors) {
    // Every tensor a cone lists is a root or was reached through a link.
    const reach = reaches.get(tid);
    if (!reach) throw new Error(`cone lists "${tid}" with no link reaching it`);
    const t = graph.tensors[tid];
    const elements = count(tr.region);
    const exprs = regionSliceExprs(t.name, tr.region);
    tensors.push({
      tensorId: tid,
      name: t.name,
      depth: tr.depth,
      reach,
      elements,
      totalElements: elementCount(t.resolved),
      byteFigure: byteFigure(t, elements, tr.region),
      boxCount: tr.region.boxes.length,
      overlap: regionOverlap(tr.region).summed - elements,
      exact: tr.region.exact,
      reasons: tr.region.reasons,
      isInput: !t.producer,
      sliceExprs: exprs,
    });
  }
  tensors.sort((a, b) => a.depth - b.depth || compareText(a.name, b.name));
  return tensors;
}

/**
 * Which nodes can be views of their input, and each tensor's layout.
 *
 * `flopsOver` passes over views, which compute nothing. A plan still charges a
 * tiled view as a written copy; this is what would let it charge nothing.
 *
 * Graph inputs and computed tensors are row-major. A node whose operation
 * declares `layout` is a view when that returns a layout for its input's, and
 * a copy when it returns `"copy"`; a copy is written row-major. Only
 * single-input, single-output operations declare it, so one input decides.
 */
function viewLayouts(graph: ResolvedGraph): {
  views: Set<string>;
  layouts: Map<string, Layout>;
} {
  const layouts = new Map<string, Layout>();
  const views = new Set<string>();
  for (const node of graph.topo) {
    const { spec, ctx } = nodeContext(graph, node.id);
    const input = layouts.get(node.inputs[0]) ?? rowMajor(ctx.inShapes[0]?.length ?? 0);
    const result = spec.layout && node.inputs.length === 1 && node.outputs.length === 1
      ? spec.layout(ctx, input)
      : "copy";
    if (result !== "copy") views.add(node.id);
    for (const out of node.outputs)
      layouts.set(out, result === "copy" ? rowMajor(graph.tensors[out].resolved.length) : result);
  }
  return { views, layouts };
}

const layoutMemo = new WeakMap<ResolvedGraph, ReturnType<typeof viewLayouts>>();

/** `viewLayouts`, computed once per graph: a plan asks for it once per task. */
export function layoutsOf(graph: ResolvedGraph): ReturnType<typeof viewLayouts> {
  let layouts = layoutMemo.get(graph);
  if (!layouts) {
    layouts = viewLayouts(graph);
    layoutMemo.set(graph, layouts);
  }
  return layouts;
}

/**
 * The arithmetic that computes the given regions of produced tensors, each
 * element once, or `unknown` where one of them is an output of an operation
 * nobody described.
 *
 * Shared by cone metrics and tile plans, so a task's FLOPs and a cone's FLOPs
 * are one count over one kind of region. Graph inputs cost nothing, and a view
 * computes nothing; both are passed over.
 */
export function flopsOver(
  graph: ResolvedGraph,
  regions: ReadonlyMap<string, { region: Region }>,
  options: { byTensor?: boolean } = {}
): { flops: Figure; unknownOperations: number; byTensor?: Map<string, Figure> } {
  let flops = 0;
  let overflow = false;
  let exact = true;
  const reasons = new Set<string>();
  // Nodes whose arithmetic nobody described. One of them is enough to make the
  // FLOP total meaningless; they are collected rather than counted so the
  // reason can name them.
  const unknownWork = new Map<string, string>();
  const byTensor = options.byTensor ? new Map<string, Figure>() : undefined;
  const add = (value: number) => {
    if (!Number.isSafeInteger(value) || flops > Number.MAX_SAFE_INTEGER - value) {
      overflow = true;
      return;
    }
    flops += value;
  };
  const { views } = layoutsOf(graph);
  for (const node of graph.topo) {
    if (views.has(node.id)) continue;
    const { spec, ctx } = nodeContext(graph, node.id);
    node.outputs.forEach((tid, slot) => {
      const region = regions.get(tid)?.region;
      if (!region) return;
      // An operation that cannot say what it computes returns zero FLOPs. Recording the node
      // stops that zero from being summed in beside real upper bounds as if it were one.
      if (spec.unknownWork) {
        unknownWork.set(node.id, opLabel(node));
        byTensor?.set(tid, figure(0, "unknown", [`unknown work in ${opLabel(node)}`]));
        return;
      }
      if (!region.exact) {
        exact = false;
        region.reasons.forEach((reason) => reasons.add(reason));
      }
      const amount = spec.flopsForRegion
        ? spec.flopsForRegion(slot, region, ctx)
        : count(region) * spec.flopsPerElement(slot, ctx);
      add(amount);
      byTensor?.set(tid, Number.isSafeInteger(amount)
        ? figure(amount, region.exact ? "exact" : "upper", region.reasons)
        : figure(0, "unknown", ["FLOP count exceeds safe integer range"]));
    });
  }
  // Unknown beats every other claim: a total that skipped an operation's
  // arithmetic entirely is not an upper bound on the work, and a reader who
  // saw one number would have no way to tell.
  const total: Figure = unknownWork.size || overflow
    ? figure(0, "unknown", [
        ...[...unknownWork.values()].map((op) => `unknown work in ${op}`),
        ...(overflow ? ["FLOP count exceeds safe integer range"] : []),
      ])
    : figure(flops, exact ? "exact" : "upper", [...reasons]);
  return { flops: total, unknownOperations: unknownWork.size, ...(byTensor && { byTensor }) };
}

export function computeMetrics(graph: ResolvedGraph, back: PropResult): AggregateReadout {
  const { flops: flopsFigure, unknownOperations } = flopsOver(graph, back.tensors);

  const tensors = coneReadout(graph, back);
  // Each byte bucket carries only the rows it actually summed. A widened weight
  // does not make the output-byte figure a bound, and saying it did would put a
  // `\u2264` on a number that is a count.
  const { views } = layoutsOf(graph);
  const bucketOf = (t: TensorReadout) => {
    if (t.isInput) return "input";
    if (back.roots.includes(t.tensorId)) return "output";
    const producer = graph.tensors[t.tensorId].producer;
    return producer && views.has(producer.nodeId) ? "view" : "intermediate";
  };
  const bytesIn = (bucket: string): Figure => {
    const rows = tensors.filter((t) => bucketOf(t) === bucket);
    return sumFigures(rows.map((t) => t.byteFigure));
  };

  const inputBytes = bytesIn("input");
  const intermediateBytes = bytesIn("intermediate");
  const outputBytes = bytesIn("output");

  const figures = [flopsFigure, inputBytes, intermediateBytes, outputBytes];
  return {
    flops: flopsFigure,
    unknownOperations,
    inputBytes,
    intermediateBytes,
    outputBytes,
    tensors,
    exact: figures.every((f) => f.status === "exact"),
    reasons: sortedReasons(...figures.map((f) => f.reasons)),
  };
}
