/** Graph IR: types, validation, topological sort, symbolic shape resolution. */

import { getOp } from "./ops/index";
import { canonicalAttrs, checkAttrs, type KindType } from "./ops/kinds";
import { dimSymbols, GraphError, GraphErrorSubject, GraphWarning, resolveShape, Shape, Sym } from "./shapes";
import { compareDims, dimCache, type DimContext } from "./dim-algebra";
import { DTYPES, DTYPE_BYTES, DType, type DTypeWidening } from "./dtypes";
import type { AxisNames, Cardinality, OpCtx, SymEquality } from "./ops/types";

export type { Shape, Sym } from "./shapes";
export type { DType } from "./dtypes";

export type Tensor = {
  id: string;
  name: string;
  shape: Shape;
  resolved?: number[]; // populated by resolveGraph
  /** Inputs declare this; produced tensors are canonicalized by `inferDTypes` during resolution. */
  dtype: DType;
  /** Source storage was represented by a wider canonical dtype; byte counts are upper bounds. */
  dtypeWidening?: DTypeWidening;
  /** One name per axis, parallel to `shape`; holes are axes with no name. */
  axisNames?: AxisNames;
  /**
   * Symbolic extents for every axis, populated by resolution: a declared
   * tensor's own dimensions, and for a produced tensor whatever its operation
   * could carry across. An axis with no symbol holds its literal extent, so
   * this is always full length and always evaluates to `resolved`.
   */
  symShape?: Shape;
  /**
   * Per axis, whether `symShape` holds an expression (or a literal the source
   * wrote) that gives the extent for every binding, rather than the number the
   * extent happens to be now. `symShape` is for display and writes an axis it
   * has no expression for as its current extent - a convolution's or a pool's
   * spatial axis - which reads the same as a literal. Anything that reasons
   * across bindings must ask this first. Populated by resolution.
   */
  symProven?: boolean[];
  /** Display-only: distinguishes a learned parameter from an activation. */
  role?: "activation" | "weight";
  producer?: { nodeId: string; slot: number }; // absent => graph input
};

export type Node = {
  id: string;
  op: string;
  inputs: string[]; // tensor ids
  outputs: string[]; // tensor ids
  attrs: Record<string, unknown>;
  label?: string;
};

export type Graph = {
  nodes: Node[];
  tensors: Record<string, Tensor>;
  params: Record<string, number>;
  /**
   * Symbols defined by an expression over the parameters and the derived
   * symbols before them, in declaration order: `E = H*D`. They size
   * dimensions like a parameter and take part in symbolic shapes under their
   * own name, but their value follows from their definition, so they are not
   * in `params` and nothing offers to set them.
   */
  derived?: Record<string, Sym>;
};

export type ResolvedTensor = Tensor & { resolved: number[]; symShape: Shape; symProven: boolean[] };

export type ResolvedGraph = Omit<Graph, "tensors"> & {
  tensors: Record<string, ResolvedTensor>;
  /** Bindings read while resolving declared dimensions and inferring shapes.
   * Includes operation shape attributes even when symbolic display falls back
   * to literals. Declaration order, distinct, and structured-cloneable. */
  shapeParameters: readonly string[];
  /** Facts about the graph that did not stop it resolving, in topological
   * order: extents that agree only for the current bindings. */
  warnings: readonly GraphWarning[];
  topo: Node[]; // topological order
  consumers: Record<string, { nodeId: string; slot: number }[]>;
  shapesOf: (ids: string[]) => number[][];
};

/** Structured-cloneable form used at Worker boundaries. Operation behavior
 * remains registry-owned, so the only non-data field a resolved graph loses in
 * transit is the small `shapesOf` convenience function. */
export type ResolvedGraphData = Omit<ResolvedGraph, "shapesOf">;

export function resolvedGraphData(graph: ResolvedGraph): ResolvedGraphData {
  const { shapesOf: _shapesOf, ...data } = graph;
  return data;
}

/** Reattach the one executable field stripped by `resolvedGraphData`.
 * Validation and inference have already happened in the originating realm. */
export function hydrateResolvedGraph(data: ResolvedGraphData): ResolvedGraph {
  return { ...data, shapesOf: (ids) => ids.map((id) => data.tensors[id].resolved) };
}

function validateCardinality(
  node: Node,
  side: "input" | "output",
  count: number,
  contract: Cardinality
): void {
  const min = typeof contract === "number" ? contract : contract.min;
  const max = typeof contract === "number" ? contract : contract.max;
  if (count >= min && (max === undefined || count <= max)) return;
  const expected =
    typeof contract === "number"
      ? `${contract}`
      : max === undefined
        ? `at least ${min}`
        : `${min} to ${max}`;
  const singular =
    typeof contract === "number"
      ? contract === 1
      : contract.max === undefined && contract.min === 1;
  const detail = `expected ${expected} ${side}${singular ? "" : "s"}, got ${count}`;
  throw new GraphError(`node "${node.id}" (${node.op}): ${detail}`, "GRAPH_ARITY", { kind: "node", id: node.id }, detail);
}

/**
 * Clone the canonical, serializable portion of a graph.
 *
 * Graph resolution annotates tensors and normalizes attrs. Keeping that work on
 * a private copy makes compilation referentially transparent: callers may cache,
 * diff, or recompile their source graph without resolution leaking state into it.
 */
function cloneGraph(source: Graph): Graph {
  const cloneValue = (value: unknown): unknown => {
    if (Array.isArray(value)) return value.map(cloneValue);
    if (value && typeof value === "object")
      return Object.fromEntries(
        Object.entries(value as Record<string, unknown>).map(([key, item]) => [key, cloneValue(item)])
      );
    return value;
  };

  const tensors = Object.create(null) as Record<string, Tensor>;
  for (const [id, tensor] of Object.entries(source.tensors)) {
    tensors[id] = {
      id: tensor.id,
      name: tensor.name,
      shape: tensor.shape.slice(),
      dtype: tensor.dtype,
      ...(tensor.dtypeWidening
        ? { dtypeWidening: { ...tensor.dtypeWidening } }
        : {}),
      ...(tensor.axisNames ? { axisNames: tensor.axisNames.slice() } : {}),
      ...(tensor.symShape ? { symShape: tensor.symShape.slice() } : {}),
      ...(tensor.role ? { role: tensor.role } : {}),
    };
  }
  const params = Object.assign(
    Object.create(null) as Record<string, number>,
    source.params
  );
  return {
    nodes: source.nodes.map((node) => ({
      id: node.id,
      op: node.op,
      inputs: node.inputs.slice(),
      outputs: node.outputs.slice(),
      attrs: cloneValue(node.attrs) as Record<string, unknown>,
      ...(node.label !== undefined ? { label: node.label } : {}),
    })),
    tensors,
    params,
    ...(source.derived
      ? { derived: Object.assign(Object.create(null) as Record<string, Sym>, source.derived) }
      : {}),
  };
}

const nodeIndex = new WeakMap<ResolvedGraph, Map<string, Node>>();

/** A node by id, from an index built once per resolved graph. */
export function nodeById(graph: ResolvedGraph, id: string): Node | undefined {
  let index = nodeIndex.get(graph);
  if (!index) {
    index = new Map(graph.nodes.map((node) => [node.id, node]));
    nodeIndex.set(graph, index);
  }
  return index.get(id);
}

/** The node that computes a tensor, or undefined for a graph input. */
export function producerNode(graph: ResolvedGraph, tensorId: string): Node | undefined {
  const producer = graph.tensors[tensorId]?.producer;
  return producer ? nodeById(graph, producer.nodeId) : undefined;
}

/**
 * The tensors nothing consumes - what the graph is for. A produced tensor with
 * no consumer is a result; an unused *input* is a loose end, not an output, so
 * it is not one of these.
 */
export function graphOutputs(graph: ResolvedGraph): ResolvedTensor[] {
  return Object.values(graph.tensors).filter(
    (tensor) => tensor.producer && !graph.consumers[tensor.id]?.length
  );
}

/** An input's names as a full-length array, so an op's mapping can index by
 * axis without first checking whether the tensor was named at all. */
function axisNamesOf(tensor: Tensor, rank: number): AxisNames {
  const declared = tensor.axisNames ?? [];
  return Array.from({ length: rank }, (_, axis) => declared[axis]);
}

/**
 * Keep only the symbolic extents that are actually true of this tensor.
 *
 * An operation proposes; the resolver checks. Every axis is evaluated against
 * the bound parameters and kept only if it comes out at the extent inference
 * actually produced - anything else falls back to the literal. A symbol is read
 * as a claim about the graph, so a plausible-but-wrong one misinforms in a way
 * a plain number cannot, and no mapping is trusted far enough to do that.
 */
function verifiedSymShape(
  proposed: readonly (Sym | null)[] | undefined,
  extents: number[],
  params: Record<string, number>
): Shape {
  return extents.map((extent, axis) => {
    const sym = proposed?.[axis];
    if (sym === undefined || sym === null) return extent;
    try {
      return resolveShape([sym], params)[0] === extent ? sym : extent;
    } catch {
      return extent;
    }
  });
}

/**
 * Symbolic shapes for the equality checks, kept apart from `symShape`.
 *
 * `symShape` is for display, and writes an axis it has no expression for as
 * its literal extent. That is the right thing to show, but the wrong thing to
 * reason with: a literal `8` the author wrote is a constant, while an `8` that
 * a convolution derived from `H` is not, and an equality check that cannot
 * tell them apart refutes programs that are correct. Here every such axis is
 * a fresh opaque symbol instead, bound to its extent only so that expressions
 * built on it can still be verified numerically.
 */
class FormalShapes {
  private readonly shapes = new Map<string, Shape>();
  /** Symbols standing for extents with no known expression. */
  readonly unknowns = new Set<string>();
  /** Derived symbols' canonical forms, shared by every check in this graph. */
  readonly cache = dimCache();
  /** The parameters and derived symbols, plus each unknown bound to its
   * actual extent. */
  private readonly values: Record<string, number>;
  private count = 0;

  constructor(
    private readonly params: Record<string, number>,
    readonly definitions: Readonly<Record<string, Sym>>
  ) {
    this.values = Object.assign(Object.create(null) as Record<string, number>, params);
  }

  private unknown(extent: number): string {
    let name: string;
    do name = `_$${this.count++}`;
    while (Object.prototype.hasOwnProperty.call(this.params, name));
    this.unknowns.add(name);
    this.values[name] = extent;
    return name;
  }

  /** Keep each proposed expression that evaluates to the extent inferred; any
   * other axis becomes unknown, exactly as `verifiedSymShape` falls back. */
  set(id: string, proposed: readonly (Sym | null)[] | undefined, extents: number[]): void {
    this.shapes.set(
      id,
      extents.map((extent, axis) => {
        const sym = proposed?.[axis];
        if (sym === undefined || sym === null) return this.unknown(extent);
        try {
          return resolveShape([sym], this.values)[0] === extent ? sym : this.unknown(extent);
        } catch {
          return this.unknown(extent);
        }
      })
    );
  }

  get(id: string): Shape {
    return this.shapes.get(id)!;
  }

  get comparison(): DimContext {
    return { opaque: this.unknowns, definitions: this.definitions, cache: this.cache };
  }

  /** Per axis of a tensor, whether its extent has an expression free of
   * unknowns: one that holds for every binding, not only this one. */
  proven(id: string): boolean[] {
    return this.get(id).map((sym) => !dimSymbols(sym).some((name) => this.unknowns.has(name)));
  }

  /** An expression as the author can read it: an unknown shows its extent. */
  readable(sym: Sym): string {
    return String(sym).replace(/_\$\d+/g, (name) =>
      this.unknowns.has(name) ? String(this.values[name]) : name
    );
  }

  /** The bindings an expression is evaluated under, for a message: the
   * parameters it reads, and the definitions of the derived symbols it reads
   * them through. */
  bindings(syms: Sym[]): string {
    const params: string[] = [];
    const definitions: string[] = [];
    const seen = new Set<string>();
    const visit = (name: string): void => {
      if (seen.has(name) || this.unknowns.has(name)) return;
      seen.add(name);
      if (Object.prototype.hasOwnProperty.call(this.definitions, name)) {
        const definition = this.definitions[name];
        definitions.push(`${name} = ${definition}`);
        dimSymbols(definition).forEach(visit);
      } else params.push(`${name}=${this.params[name]}`);
    };
    syms.flatMap(dimSymbols).forEach(visit);
    return params.join(", ") + (definitions.length ? `, where ${definitions.join(", ")}` : "");
  }
}

/**
 * Report an operation whose required equalities hold only for the current
 * bindings. Each has already passed numerically, so a pair the algebra calls
 * `different` is two expressions that coincide here and nowhere in general.
 *
 * A warning rather than an error: the graph is valid as bound, and a quick
 * experiment with two parameters of one value is a reasonable thing to run.
 * What the author is told is which change of binding would break it.
 */
function symEqualityWarnings(node: Node, equalities: SymEquality[], formal: FormalShapes): GraphWarning[] {
  const warnings: GraphWarning[] = [];
  const context = formal.comparison;
  const isOne = (sym: Sym) => compareDims(sym, 1, context) === "same";
  for (const eq of equalities) {
    if (eq.orOne && (isOne(eq.left) || (eq.orOne === "either" && isOne(eq.right)))) continue;
    if (compareDims(eq.left, eq.right, context) !== "different") continue;
    const bindings = formal.bindings([eq.left, eq.right]);
    const detail =
      `${eq.what} must be equal; ` +
      `${formal.readable(eq.left)} and ${formal.readable(eq.right)} agree ` +
      `${bindings ? `for ${bindings}` : "here"} but are different expressions, so other ` +
      `values can break this. Write both with one symbol, or a derived one, to keep them equal`;
    warnings.push({
      message: `node "${node.id}" (${node.op}): ${detail}`,
      detail,
      code: "GRAPH_SYMBOLIC_SHAPE",
      subject: {
        kind: "node",
        id: node.id,
        ...(eq.attribute !== undefined ? { attribute: eq.attribute } : {}),
        ...(eq.input !== undefined ? { input: eq.input } : {}),
      },
    });
  }
  return warnings;
}

/** Every exact count exposed by the engine is a JavaScript number. Reject a
 * tensor before execution when either its element count or canonical storage
 * bytes cannot be represented exactly. */
function validateTensorCardinality(shape: number[], dtype: DType, subject: GraphErrorSubject): void {
  let elements = 1;
  for (const extent of shape) {
    if (extent === 0) {
      elements = 0;
      break;
    }
    if (elements > Number.MAX_SAFE_INTEGER / extent)
      throw new GraphError(
        `tensor "${subject.id}": element count is past the safe integer range`,
        "GRAPH_SHAPE",
        subject
      );
    elements *= extent;
  }
  if (elements > Number.MAX_SAFE_INTEGER / DTYPE_BYTES[dtype])
    throw new GraphError(
      `tensor "${subject.id}": canonical byte size is past the safe integer range`,
      "GRAPH_SHAPE",
      subject
    );
}

/** The attribute kinds whose values hold dimension expressions. */
const EXTENT_KINDS: ReadonlySet<KindType> = new Set<KindType>(["shape", "shapes", "splitSizes", "sliceBounds"]);

/**
 * The symbols a node's attributes read: the dimension expressions in the
 * attributes whose kind holds extents. A word anywhere else - an implied
 * `fn: "exp"`, an enum member, an axis name - is not a symbol, even when a
 * parameter has the same name.
 */
function attrSymbols(n: Node): Set<string> {
  const into = new Set<string>();
  const walk = (value: unknown): void => {
    if (typeof value === "string") dimSymbols(value).forEach((name) => into.add(name));
    else if (Array.isArray(value)) value.forEach(walk);
  };
  const kinds = getOp(n.op)?.attrs ?? {};
  for (const [attr, kind] of Object.entries(kinds)) if (EXTENT_KINDS.has(kind.type)) walk(n.attrs?.[attr]);
  return into;
}

/**
 * Remove one failed subject and everything that depended on it.
 *
 * Used only by `resolveGraphCollecting`. Pruning the dependents is the whole
 * point: a node whose input never resolved will fail for a reason that is not
 * the author's, and reporting that would bury the one error they can act on.
 */
function pruneSubject(g: Graph, subject: GraphErrorSubject): Graph {
  const deadTensors = new Set<string>();
  const deadNodes = new Set<string>();
  if (subject.kind === "tensor") deadTensors.add(subject.id);
  if (subject.kind === "node") {
    deadNodes.add(subject.id);
    for (const n of g.nodes) if (n.id === subject.id) n.outputs.forEach((t) => deadTensors.add(t));
  }
  // A failed size parameter or shape definition takes with it the definitions
  // written over it, the declared shapes and the operations that read any of
  // them: each would otherwise fail again on the unbound name, a second error
  // for the one mistake. What reads none of them is still resolved and checked.
  let params = g.params;
  let derived = g.derived;
  if (subject.kind === "parameter") {
    const dead = new Set([subject.id]);
    for (const [name, definition] of Object.entries(g.derived ?? {}))
      if (dimSymbols(definition).some((sym) => dead.has(sym))) dead.add(name);
    const reads = (syms: Iterable<string>) => [...syms].some((sym) => dead.has(sym));
    params = Object.fromEntries(Object.entries(g.params).filter(([name]) => !dead.has(name)));
    if (g.derived) derived = Object.fromEntries(Object.entries(g.derived).filter(([name]) => !dead.has(name)));
    for (const [id, t] of Object.entries(g.tensors)) if (reads(t.shape.flatMap(dimSymbols))) deadTensors.add(id);
    for (const n of g.nodes) {
      if (!reads(attrSymbols(n))) continue;
      deadNodes.add(n.id);
      n.outputs.forEach((t) => deadTensors.add(t));
    }
  }

  for (let changed = true; changed; ) {
    changed = false;
    for (const n of g.nodes) {
      if (deadNodes.has(n.id)) continue;
      if (![...n.inputs, ...n.outputs].some((t) => deadTensors.has(t))) continue;
      deadNodes.add(n.id);
      n.outputs.forEach((t) => {
        if (!deadTensors.has(t)) {
          deadTensors.add(t);
          changed = true;
        }
      });
      changed = true;
    }
  }

  const tensors = Object.create(null) as Record<string, Tensor>;
  for (const [id, t] of Object.entries(g.tensors)) if (!deadTensors.has(id)) tensors[id] = t;
  return {
    nodes: g.nodes.filter((n) => !deadNodes.has(n.id)),
    tensors,
    params,
    ...(derived ? { derived } : {}),
  };
}

export type CollectedResolution = {
  /** Resolution of the graph with every failed subject pruned out; null when
   * even the pruned graph could not be resolved. */
  resolved: ResolvedGraph | null;
  errors: GraphError[];
};

/**
 * Resolve, reporting every independent failure rather than only the first.
 *
 * Implemented by resolving repeatedly and pruning the subject of each error,
 * deliberately rather than by threading an error list through `resolveGraph`.
 * A second, collecting copy of that validation would be free to drift from the
 * throwing one, and the two disagreeing about whether a graph is valid is a
 * worse failure than the extra passes cost: resolution is milliseconds and the
 * loop runs once per *distinct* error, which is a handful.
 *
 * An error with no locatable subject - a cycle, a malformed graph - ends the
 * loop, because there is nothing to prune and retrying would not terminate. A
 * failed size parameter or shape definition is pruned with everything that
 * reads it, so branches written without it are still checked.
 */
export function resolveGraphCollecting(source: Graph): CollectedResolution {
  const errors: GraphError[] = [];
  let working = source;
  // Bounded by construction (each pass prunes at least one node, tensor,
  // parameter or definition), but capped anyway so a future pruning bug cannot
  // spin.
  const limit =
    source.nodes.length +
    Object.keys(source.tensors).length +
    Object.keys(source.params).length +
    Object.keys(source.derived ?? {}).length +
    1;
  for (let pass = 0; pass <= limit; pass++) {
    try {
      return { resolved: resolveGraph(working), errors };
    } catch (e) {
      if (!(e instanceof GraphError)) throw e;
      errors.push(e);
      if (!e.subject) return { resolved: null, errors };
      const pruned = pruneSubject(cloneGraph(working), e.subject);
      if (
        pruned.nodes.length === working.nodes.length &&
        Object.keys(pruned.tensors).length === Object.keys(working.tensors).length &&
        Object.keys(pruned.params).length === Object.keys(working.params).length &&
        Object.keys(pruned.derived ?? {}).length === Object.keys(working.derived ?? {}).length
      )
        return { resolved: null, errors };
      working = pruned;
    }
  }
  return { resolved: null, errors };
}

/** Validate structure, resolve shapes, infer intermediate/output shapes, topo sort. */
export function resolveGraph(source: Graph): ResolvedGraph {
  const g = cloneGraph(source);
  for (const [name, value] of Object.entries(g.params))
    if (!Number.isSafeInteger(value) || value <= 0)
      throw new GraphError(
        `parameter "${name}": bad binding ${name}=${value}`,
        "GRAPH_SHAPE",
        { kind: "parameter", id: name }
      );
  // Derived symbols evaluate in declaration order, each over the parameters
  // and the derived symbols before it, so a definition cannot be cyclic: a
  // forward reference is an unbound symbol.
  const bindings = Object.assign(Object.create(null) as Record<string, number>, g.params);
  /** The parameters each derived symbol is ultimately written in. */
  const derivedFrom = new Map<string, string[]>();
  for (const [name, definition] of Object.entries(g.derived ?? {})) {
    const subject = { kind: "parameter" as const, id: name };
    if (Object.prototype.hasOwnProperty.call(bindings, name))
      throw new GraphError(
        `derived symbol "${name}" is already defined`,
        "GRAPH_DEFINITION",
        subject
      );
    try {
      bindings[name] = resolveShape([definition], bindings)[0];
    } catch (e) {
      throw new GraphError(
        `derived symbol "${name}" = ${definition}: ${(e as Error).message}`,
        e instanceof GraphError ? e.code : "GRAPH_SHAPE",
        subject
      );
    }
    derivedFrom.set(name, [
      ...new Set(dimSymbols(definition).flatMap((sym) => derivedFrom.get(sym) ?? [sym])),
    ]);
  }
  const usedParameters = new Set<string>();
  // Record semantic binding reads at the shape engine's existing boundary.
  // Operators continue resolving their own attributes; names in arbitrary
  // labels, comments or strings are never scanned for supposed dependencies.
  // Reading a derived symbol reads the parameters it is defined over.
  const shapeParams = new Proxy(bindings, {
    get(values, key, receiver) {
      if (typeof key === "string") {
        const from = derivedFrom.get(key);
        if (from) from.forEach((name) => usedParameters.add(name));
        else if (Object.prototype.hasOwnProperty.call(values, key)) usedParameters.add(key);
      }
      return Reflect.get(values, key, receiver);
    },
  });
  const tensorIds = new Set(Object.keys(g.tensors));
  const producers = new Map<string, { nodeId: string; slot: number }>();
  const nodeIds = new Set<string>();

  for (const n of g.nodes) {
    if (nodeIds.has(n.id))
      throw new GraphError(`duplicate node id "${n.id}"`, "GRAPH_DEFINITION", {
        kind: "node",
        id: n.id,
      });
    nodeIds.add(n.id);
    const spec = getOp(n.op);
    if (!spec)
      throw new GraphError(`node "${n.id}": unknown op "${n.op}"`, "GRAPH_UNKNOWN_OP", {
        kind: "node",
        id: n.id,
      });
    for (const t of [...n.inputs, ...n.outputs])
      if (!tensorIds.has(t))
        throw new GraphError(
          `node "${n.id}" references missing tensor "${t}"`,
          "GRAPH_DEFINITION",
          { kind: "node", id: n.id }
        );
    validateCardinality(n, "input", n.inputs.length, spec.arity.inputs);
    validateCardinality(n, "output", n.outputs.length, spec.arity.outputs);
    // Only what can be checked without the operands: canonical values need
    // the inputs' shapes and are made during inference below.
    const problem = checkAttrs(spec.attrs, n.attrs ?? {});
    if (problem)
      throw new GraphError(
        `node "${n.id}" (${n.op}): bad attrs: ${problem.message}`,
        "GRAPH_INVALID_ATTRIBUTES",
        { kind: "node", id: n.id, attribute: problem.attribute },
        problem.message
      );
    for (let s = 0; s < n.outputs.length; s++) {
      const t = n.outputs[s];
      if (producers.has(t))
        throw new GraphError(`tensor "${t}" has multiple producers`, "GRAPH_DEFINITION", {
          kind: "tensor",
          id: t,
        });
      producers.set(t, { nodeId: n.id, slot: s });
    }
  }

  for (const [id, t] of Object.entries(g.tensors)) {
    if (t.id !== id)
      throw new GraphError(`tensor key "${id}" != id "${t.id}"`, "GRAPH_DEFINITION", {
        kind: "tensor",
        id,
      });
    t.producer = producers.get(id);
    if (t.producer) {
      // Produced names are derived metadata. Ignore any serialized copy and
      // recompute it from the operation, just like resolved shapes and dtypes.
      delete t.axisNames;
      delete t.dtypeWidening;
    } else if (t.axisNames) {
      if (t.axisNames.length !== t.shape.length)
        throw new GraphError(
          `tensor "${id}": ${t.axisNames.length} axis names for rank ${t.shape.length}`,
          "GRAPH_DEFINITION",
          { kind: "tensor", id }
        );
      if (t.axisNames.some((name) => name !== undefined && typeof name !== "string"))
        throw new GraphError(
          `tensor "${id}": axis names must be strings`,
          "GRAPH_DEFINITION",
          { kind: "tensor", id }
        );
      const named = t.axisNames.filter((name): name is string => name !== undefined);
      if (named.length && named.length !== t.axisNames.length)
        throw new GraphError(
          `tensor "${id}": name every axis or none`,
          "GRAPH_DEFINITION",
          { kind: "tensor", id }
        );
      if (new Set(named).size !== named.length)
        throw new GraphError(
          `tensor "${id}": duplicate axis name`,
          "GRAPH_DEFINITION",
          { kind: "tensor", id }
        );
      // An all-hole wire representation is equivalent to no names at all.
      if (!named.length) delete t.axisNames;
    }
    if (!DTYPES.includes(t.dtype))
      throw new GraphError(`tensor "${id}": invalid dtype "${String(t.dtype)}"`, "GRAPH_DTYPE", {
        kind: "tensor",
        id,
      });
  }

  // Topo sort (Kahn) over nodes via tensor producer edges.
  const nodeOf = new Map(g.nodes.map((n) => [n.id, n]));
  const indeg = new Map<string, number>();
  const dependents = new Map<string, string[]>();
  for (const n of g.nodes) {
    let d = 0;
    for (const t of n.inputs) {
      const p = producers.get(t);
      if (p) {
        d++;
        const arr = dependents.get(p.nodeId) ?? [];
        arr.push(n.id);
        dependents.set(p.nodeId, arr);
      }
    }
    indeg.set(n.id, d);
  }
  const queue = g.nodes.filter((n) => indeg.get(n.id) === 0).map((n) => n.id);
  queue.sort();
  const topo: Node[] = [];
  while (queue.length) {
    const id = queue.shift()!;
    topo.push(nodeOf.get(id)!);
    for (const dep of dependents.get(id) ?? []) {
      const d = indeg.get(dep)! - 1;
      indeg.set(dep, d);
      if (d === 0) queue.push(dep);
    }
  }
  if (topo.length !== g.nodes.length) throw new GraphError("graph has a cycle", "GRAPH_CYCLE");

  // Resolve declared shapes, then infer through the DAG.
  const formal = new FormalShapes(bindings, g.derived ?? {});
  const warnings: GraphWarning[] = [];
  for (const t of Object.values(g.tensors)) {
    if (t.producer) continue;
    try {
      t.resolved = resolveShape(t.shape, shapeParams);
      validateTensorCardinality(t.resolved, t.dtype, { kind: "tensor", id: t.id });
      t.symShape = verifiedSymShape(t.shape, t.resolved, bindings);
      formal.set(t.id, t.shape, t.resolved);
    } catch (e) {
      throw new GraphError(
        `tensor "${t.id}": shape resolution failed: ${(e as Error).message}`,
        "GRAPH_SHAPE",
        { kind: "tensor", id: t.id }
      );
    }
  }

  for (const n of topo) {
    const spec = getOp(n.op)!;
    const inShapes = n.inputs.map((t) => {
      const r = g.tensors[t].resolved;
      if (!r)
        throw new GraphError(
          `node "${n.id}": input "${t}" has unresolved shape`,
          "GRAPH_SHAPE",
          { kind: "node", id: n.id }
        );
      return r;
    });
    const inAxisNames = n.inputs.map((id, slot) => axisNamesOf(g.tensors[id], inShapes[slot].length));
    // The written attributes become the canonical ones every later step and
    // every analysis reads. The source graph keeps what was written.
    const canonical = canonicalAttrs(spec.attrs, {
      inShapes,
      inAxisNames,
      written: n.attrs ?? {},
      params: shapeParams,
      outputCount: n.outputs.length,
    });
    if ("problem" in canonical)
      throw new GraphError(
        `node "${n.id}" (${n.op}): bad attrs: ${canonical.problem.message}`,
        "GRAPH_INVALID_ATTRIBUTES",
        { kind: "node", id: n.id, attribute: canonical.problem.attribute },
        canonical.problem.message
      );
    n.attrs = canonical.attrs;
    try {
      spec.validateArity?.(n.inputs.length, n.outputs.length, n.attrs);
    } catch (e) {
      throw new GraphError(
        `node "${n.id}" (${n.op}): ${(e as Error).message}`,
        "GRAPH_ARITY",
        { kind: "node", id: n.id },
        (e as Error).message
      );
    }
    let outShapes: number[][];
    try {
      outShapes = spec.inferShapes(inShapes, n.attrs, shapeParams);
    } catch (e) {
      throw new GraphError(
        `node "${n.id}" (${n.op}): shape inference failed: ${(e as Error).message}`,
        "GRAPH_SHAPE",
        { kind: "node", id: n.id },
        (e as Error).message
      );
    }
    if (outShapes.length !== n.outputs.length)
      throw new GraphError(
        `node "${n.id}": inferShapes returned ${outShapes.length} shapes for ${n.outputs.length} outputs`,
        "GRAPH_SHAPE",
        { kind: "node", id: n.id }
      );
    for (let slot = 0; slot < outShapes.length; slot++) {
      const inferred = outShapes[slot];
      if (!Array.isArray(inferred))
        throw new GraphError(
          `node "${n.id}" (${n.op}): inferred output ${slot} is not a shape`,
          "GRAPH_SHAPE",
          { kind: "node", id: n.id }
        );
      for (let axis = 0; axis < inferred.length; axis++) {
        const extent = inferred[axis];
        if (!Number.isSafeInteger(extent) || extent < 0)
          throw new GraphError(
            `node "${n.id}" (${n.op}): inferred output ${slot}, axis ${axis} has invalid extent ${String(extent)}`,
            "GRAPH_SHAPE",
            { kind: "node", id: n.id },
            `inferred output ${slot}, axis ${axis} has invalid extent ${String(extent)}`
          );
      }
    }
    let outNames: AxisNames[] | null = null;
    if (spec.inferAxisNames) {
      // A bad mapping is an operation bug, not a bad graph, so it is reported
      // the same way a bad `inferShapes` is rather than silently dropping names.
      try {
        outNames = spec.inferAxisNames(
          inAxisNames,
          { inShapes, outShapes, attrs: n.attrs }
        );
      } catch (e) {
        throw new GraphError(
          `node "${n.id}" (${n.op}): axis-name inference failed: ${(e as Error).message}`,
          "GRAPH_INVALID",
          { kind: "node", id: n.id }
        );
      }
      if (outNames.length !== n.outputs.length)
        throw new GraphError(
          `node "${n.id}" (${n.op}): inferAxisNames returned ${outNames.length} name sets for ${n.outputs.length} outputs`,
          "GRAPH_INVALID",
          { kind: "node", id: n.id }
        );
      for (let slot = 0; slot < outNames.length; slot++) {
        const names = outNames[slot];
        if (!Array.isArray(names) || names.length !== outShapes[slot].length)
          throw new GraphError(
            `node "${n.id}" (${n.op}): inferAxisNames returned ` +
              `${Array.isArray(names) ? names.length : "a non-array"} names for output ${slot} ` +
              `of rank ${outShapes[slot].length}`,
            "GRAPH_INVALID",
            { kind: "node", id: n.id }
          );
        if (names.some((name) => name !== undefined && typeof name !== "string"))
          throw new GraphError(
            `node "${n.id}" (${n.op}): inferAxisNames returned an invalid name for output ${slot}`,
            "GRAPH_INVALID",
            { kind: "node", id: n.id }
          );
      }
    }

    let outSyms: (Sym | null)[][] | null = null;
    if (spec.inferSymShapes) {
      try {
        outSyms = spec.inferSymShapes(
          n.inputs.map((id) => g.tensors[id].symShape ?? g.tensors[id].resolved!),
          { inShapes, outShapes, attrs: n.attrs }
        );
      } catch (e) {
        throw new GraphError(
          `node "${n.id}" (${n.op}): symbolic shape inference failed: ${(e as Error).message}`,
          "GRAPH_INVALID",
          { kind: "node", id: n.id }
        );
      }
      if (!Array.isArray(outSyms) || outSyms.length !== n.outputs.length)
        throw new GraphError(
          `node "${n.id}" (${n.op}): inferSymShapes returned ` +
            `${Array.isArray(outSyms) ? outSyms.length : "a non-array"} shapes for ${n.outputs.length} outputs`,
          "GRAPH_INVALID",
          { kind: "node", id: n.id }
        );
      for (let slot = 0; slot < outSyms.length; slot++) {
        const syms = outSyms[slot];
        if (!Array.isArray(syms) || syms.length !== outShapes[slot].length)
          throw new GraphError(
            `node "${n.id}" (${n.op}): inferSymShapes returned ` +
              `${Array.isArray(syms) ? syms.length : "a non-array"} dimensions for output ${slot} ` +
              `of rank ${outShapes[slot].length}`,
            "GRAPH_INVALID",
            { kind: "node", id: n.id }
          );
        if (syms.some((sym) => sym !== null && typeof sym !== "string" && typeof sym !== "number"))
          throw new GraphError(
            `node "${n.id}" (${n.op}): inferSymShapes returned an invalid dimension for output ${slot}`,
            "GRAPH_INVALID",
            { kind: "node", id: n.id }
          );
      }
    }

    // The same mapping again over the formal shapes, so an axis whose extent
    // is unknown stays unknown downstream instead of turning into a literal.
    const formalIn = n.inputs.map((id) => formal.get(id));
    const formalCtx: OpCtx = { inShapes, outShapes, attrs: n.attrs };
    let formalOut: (Sym | null)[][] | null = null;
    try {
      if (spec.symEqualities)
        warnings.push(...symEqualityWarnings(n, spec.symEqualities(formalIn, formalCtx), formal));
      if (spec.inferSymShapes) formalOut = spec.inferSymShapes(formalIn, formalCtx, formal.comparison);
    } catch (e) {
      if (e instanceof GraphError) throw e;
      throw new GraphError(
        `node "${n.id}" (${n.op}): symbolic shape check failed: ${(e as Error).message}`,
        "GRAPH_INVALID",
        { kind: "node", id: n.id }
      );
    }

    let outDTypes: DType[];
    try {
      outDTypes = spec.inferDTypes(
        n.inputs.map((id) => g.tensors[id].dtype),
        n.attrs,
        outShapes
      );
    } catch (e) {
      throw new GraphError(
        `node "${n.id}" (${n.op}): dtype inference failed: ${(e as Error).message}`,
        "GRAPH_DTYPE",
        { kind: "node", id: n.id },
        (e as Error).message
      );
    }
    if (outDTypes.length !== n.outputs.length)
      throw new GraphError(
        `node "${n.id}" (${n.op}): inferDTypes returned ${outDTypes.length} dtypes for ${n.outputs.length} outputs`,
        "GRAPH_DTYPE",
        { kind: "node", id: n.id }
      );
    for (let slot = 0; slot < outDTypes.length; slot++)
      if (!DTYPES.includes(outDTypes[slot]))
        throw new GraphError(
          `node "${n.id}" (${n.op}): inferred output ${slot} has invalid dtype "${String(outDTypes[slot])}"`,
          "GRAPH_DTYPE",
          { kind: "node", id: n.id }
        );
    for (let s = 0; s < n.outputs.length; s++) {
      const t = g.tensors[n.outputs[s]];
      const inferred = outShapes[s];
      validateTensorCardinality(inferred, outDTypes[s], { kind: "tensor", id: t.id });
      if (t.shape.length) {
        // If a shape was declared, check consistency where resolvable.
        try {
          const declared = resolveShape(t.shape, shapeParams);
          if (declared.length !== inferred.length || declared.some((d, i) => d !== inferred[i]))
            throw new GraphError(
              `tensor "${t.id}": declared shape [${declared}] != inferred [${inferred}]`,
              "GRAPH_SHAPE",
              { kind: "tensor", id: t.id }
            );
        } catch (e) {
          if (e instanceof GraphError && e.code === "GRAPH_UNBOUND_SYMBOL") {
            /* declared with unbound syms: accept inferred */
          } else throw e;
        }
      }
      t.resolved = inferred;
      t.dtype = outDTypes[s];
      t.symShape = verifiedSymShape(outSyms?.[s], inferred, bindings);
      formal.set(t.id, formalOut?.[s], inferred);
      const names = outNames?.[s];
      if (names && names.some((v) => v !== undefined))
        t.axisNames = names.slice();
      else delete t.axisNames;
    }
  }

  const consumers = Object.create(null) as Record<string, { nodeId: string; slot: number }[]>;
  for (const id of tensorIds) consumers[id] = [];
  for (const n of g.nodes)
    n.inputs.forEach((t, slot) => consumers[t].push({ nodeId: n.id, slot }));

  // Refine once at the resolution boundary; consumers never need to guess
  // whether inference populated a tensor's numeric and symbolic dimensions.
  const tensors: Record<string, ResolvedTensor> = Object.create(null);
  for (const [id, tensor] of Object.entries(g.tensors)) {
    const { resolved, symShape } = tensor;
    if (!resolved || !symShape) throw new Error(`Unresolved tensor after inference: ${id}`);
    // A proof belongs to the expression it established. Display inference may
    // have picked another operand at the current binding.
    const symProven = formal.proven(id);
    const provenShape = formal.get(id);
    tensors[id] = {
      ...tensor,
      resolved,
      symShape: symShape.map((sym, axis) => symProven[axis] ? provenShape[axis] : sym),
      symProven,
    };
  }

  return {
    ...g,
    tensors,
    shapeParameters: Object.keys(g.params).filter((name) => usedParameters.has(name)),
    warnings,
    topo,
    consumers,
    shapesOf: (ids: string[]) => ids.map((id) => tensors[id].resolved),
  };
}
