import type { Kind } from "./kinds";
import type { Box, Region } from "../region";
import type { Tally } from "../tally";
import type { IterationDomain } from "../iteration";
import type { Sym } from "../shapes";
import type { DimContext } from "../dim-algebra";
import { DType, dtypeFamily, promoteDTypes } from "../dtypes";
import { type Limits } from "./limits";

/**
 * One tensor's own short reason: why *its* footprint has the shape it has.
 * Carried by tensor id rather than name, because a note is matched against
 * analysis rows and a display name is neither an identity nor stable.
 */
export type NoteFlag = { tensorId: string; text: string };

/**
 * A note plus the identity of the constraint it describes. Notes sharing a `key` are the
 * same statement about different tensors - three QKV projections contracting the same axis -
 * and are merged, so look-alike notes cannot crowd out a different one.
 */
export type DependencyNoteDraft = {
  text: string;
  /**
   * The constraint in one short line, read before the full text: what the
   * operation makes a tile of its output need. Written here, beside `text`,
   * because only the operation can say it in fewer words without losing it.
   */
  summary: string;
  /** Identity of the constraint; equal keys are merged. */
  key: string;
  /** The tensor the note is about, used when merging. */
  subject: string;
  /**
   * How hard this binds a kernel that wants to fuse across the operation:
   * 3 an axis consumed in full (contraction, reduction), 2 an axis closed for
   * a normalisation, 1 ordering, halo re-reads, or strided access. There is no
   * zero: a constraint not worth stating is `null`, not a note nobody reads.
   */
  severity: 1 | 2 | 3;
  /** Which tensors carry this constraint in their own footprint. */
  flags?: NoteFlag[];
};

/**
 * One name per axis, parallel to that tensor's shape. `undefined` is an axis
 * with no name to inherit, which propagation produces routinely : a reshape
 * that splits an embedding into heads knows neither new axis by name.
 */
export type AxisNames = (string | undefined)[];

/**
 * Two extents an operation needs to be equal, and how to say which. `what`
 * reads as the subject of a sentence: "input 0 axis 1 and input 1 axis 0".
 * `input` or `attribute` lets a diagnostic underline the part it is about.
 */
export type SymEquality = {
  left: Sym;
  right: Sym;
  what: string;
  /**
   * Broadcasting: the requirement is also met when this side is the expression
   * 1, which then stretches. Decided by the resolver, which knows the derived
   * symbols an operation does not.
   */
  orOne?: "left" | "either";
  input?: number;
  attribute?: string;
};

export type Attrs = Record<string, unknown>;
export type Cardinality = number | { min: number; max?: number };

/**
 * A tensor's storage, as `viewLayouts` derives it.
 *
 * `{ order }` is a dense buffer whose axes are stored in that order, outermost
 * first, named by this tensor's own axis indices: row-major is `[0, 1, ...]`,
 * and a transposed matrix over a row-major buffer is `[1, 0]`. Keeping the
 * order rather than a contiguous/strided flag is what lets two transposes that
 * undo each other come back to row-major. `strided` is a view that is no dense
 * permutation - an offset, a step or a zero stride - whose order is not tracked.
 */
export type Layout = { order: readonly number[] } | "strided";

/** Row-major storage for a tensor of this rank. */
export const rowMajor = (rank: number): Layout => ({
  order: Array.from({ length: rank }, (_, axis) => axis),
});

/**
 * Whether `layout` stores `shape` in row-major element order. Axes of extent
 * one hold a single index, so where they sit in the order changes no address.
 */
export function isRowMajor(layout: Layout, shape: readonly number[]): boolean {
  if (layout === "strided") return false;
  const wide = layout.order.filter((axis) => shape[axis] > 1);
  return wide.every((axis, i) => i === 0 || wide[i - 1] < axis);
}

export type OpCtx = {
  inShapes: number[][];
  outShapes: number[][];
  attrs: Attrs;
  /** Fallback thresholds; absent means `DEFAULT_LIMITS`. Only tests set this,
   * so that the conservative branches can be reached at oracle-sized shapes. */
  limits?: Limits;
};

/**
 * What an operation needs in order to describe, in words, the constraint it puts
 * on a cone that passes through it.
 *
 * Regions are the ones the current query actually produced, not hypothetical
 * ones: a note may only claim what the cone did. `undefined` means that tensor
 * is outside the cone entirely.
 */
export type NoteCtx = OpCtx & {
  inNames: string[];
  outNames: string[];
  /** Tensor ids, parallel to the names. Flags address rows, so they need ids. */
  inIds: string[];
  outIds: string[];
  /**
   * Verified symbolic dimensions per input, parallel to `inShapes`. For source
   * tensors these are their declarations; for intermediates they are the
   * expressions safely carried through prior operations. A reader who wrote
   * `A = Tensor(M, K)` is looking for `K`, not an internal position.
   */
  inDims: Sym[][];
  /**
   * Declared axis names per input, parallel to `inShapes`. Where `inDims` names
   * an axis's *extent* (`H*D`), this names the axis itself (`emb`). It is the
   * more useful of the two for an intermediate tensor: a produced tensor has no
   * declared shape, so without this a note about one falls back to a bare
   * position : precisely where a reader most needs the word.
   */
  inAxisNames: AxisNames[];
  inRegions: (Region | undefined)[];
  outRegions: (Region | undefined)[];
};

interface OpSpecHooks {
  name: string;
  /**
   * Every attribute this operation takes, each as one of the kinds in
   * `kinds.ts`. An attribute not named here is a hard error rather than
   * ignored: a misspelling must not quietly change what the graph computes.
   * Operation code reads only canonical values, which resolution produces from
   * these kinds with the operands in hand.
   */
  attrs: Record<string, Kind>;
  arity: { inputs: Cardinality; outputs: Cardinality };

  /** Validate counts that depend on canonical attributes rather than static ranges. */
  validateArity?(inputCount: number, outputCount: number, attrs: Attrs): void;

  inferShapes(inShapes: number[][], attrs: Attrs, params?: Record<string, number>): number[][];

  /**
   * Carry declared axis names across this operation: one `AxisNames` per output,
   * each parallel to that output's shape. `inNames` is parallel to `inShapes`
   * and always full length, so an unnamed input reads as an array of undefined.
   *
   * Omitting the hook leaves every output unnamed, deliberately: a wrong name is
   * worse than none (SYSTEM.md section 8). Name an output axis only where it is
   * genuinely the same axis as the input one it came from.
   */
  inferAxisNames?(inNames: AxisNames[], ctx: OpCtx): AxisNames[];

  /**
   * Carry symbolic extents across this operation: one full-length `Sym[]` per
   * output, an unknown axis written as its own literal extent.
   *
   * Separate from `inferAxisNames`: a name survives a change of extent and a
   * symbol does not (SYSTEM.md section 8). Omitting the hook leaves every output
   * axis literal, and `resolveGraph` drops any symbol that does not evaluate to
   * the inferred extent.
   *
   * A number is read as a literal: one the source wrote, or one carried from
   * an input that was. An extent the operation derives without an expression
   * for it - a convolution's spatial axes - is `null`. It is displayed as its
   * literal, but the symbolic checks treat it as unknown, which is what keeps
   * `conv` over `H` followed by `reshape(shape=[H/2])` from being refuted by an
   * `8` that only looked like a literal.
   * The formal pass supplies a comparison context for operations, such as
   * broadcasting, whose extent can come from different operands after rebinding.
   */
  inferSymShapes?(inSyms: Sym[][], ctx: OpCtx, comparison?: DimContext): (Sym | null)[][];

  /**
   * The extents this operation requires to be equal, as expressions over the
   * inputs' symbolic shapes: a contraction's two sides, a reshape's element
   * counts, the non-concatenated axes of a concat.
   *
   * `inferShapes` has already checked each of these numerically. The resolver
   * checks them again as expressions, and warns about a pair that is provably
   * not the same expression: `M*2` against `N*2` holds when `M` and `N` are
   * bound alike and fails for every other binding. `inSyms` holds an opaque
   * symbol wherever an extent is unknown, and a pair that depends on one is
   * left alone.
   */
  symEqualities?(inSyms: Sym[][], ctx: OpCtx): SymEquality[];

  /**
   * What to call an instance of this operation on screen, when the registry
   * name is not what the author wrote (`relu` is `elementwise`; SYSTEM.md
   * §Display names). Derived from the attributes rather than stored beside them,
   * so an edit to the attributes cannot leave a stale label behind.
   */
  displayName?(attrs: Attrs): string | undefined;

  /** Infer canonical output dtypes and validate input dtype compatibility. */
  inferDTypes(inDTypes: DType[], attrs: Attrs, outShapes: number[][]): DType[];

  /** Which parts of each input does this single output box depend on? One Region per input. */
  backward(outSlot: number, outBox: Box, ctx: OpCtx): Region[];

  /** Which parts of each output does this single input box influence? One Region per output. */
  forward(inSlot: number, inBox: Box, ctx: OpCtx): Region[];

  /**
   * Which elements of input `otherSlot` meet this box of input `slot` in the same
   * term of the computation - the operation's *entanglement* relation (SYSTEM.md
   * section 7a). Not the composition of `forward` with `backward`: for
   * `mk,kn->mn` that composition is all of `B`, while the answer here is
   * `B[k0:k1, :]`.
   *
   * Omitting the hook means callers fall back to the composition, marked
   * inexact: a real superset, so a missing implementation degrades rather than
   * lies.
   */
  coaccess?(slot: number, box: Box, otherSlot: number, ctx: OpCtx): Region;
  /**
   * `coaccess` restricted to some of the outputs is exactly `coaccess` meet
   * what those outputs read of the other operand (`coaccessWithin`). True of a
   * label join - a contraction - where restricting the outputs restricts each
   * label independently, and of an elementwise op, whose one term per output
   * reads both operands at that output. Not claimed elsewhere: for a window,
   * the taps a block meets anywhere can be more than it meets within a tile,
   * and the restriction is then a bound.
   */
  coaccessSeparable?: true;

  /**
   * How many elements of this output box read each element of input `inSlot`:
   * the dependency relation, counted per input element instead of unioned.
   * `backward` says which elements are read; this says how many
   * outputs read each one, which is the difference between an element used
   * once and one a tile reuses.
   *
   * Counted over output elements, not over terms: an output reading an element
   * through several terms of its own computation counts it once. Its support
   * must be `backward`'s region.
   *
   * An operation that declares `readsOnce` needs no hook. Omitting both falls
   * back to the box's element count on every element of `backward`'s region,
   * marked inexact: no element can be read by more outputs than the box holds,
   * so a missing implementation degrades to an upper bound.
   */
  multiplicity?(outSlot: number, outBox: Box, inSlot: number, ctx: OpCtx): Tally;

  /**
   * Each input element is read by at most one element of each output: a
   * reduction, a permutation, a copy, a slice, a concatenation. The count is
   * then 1 on every element `backward` names, which is a property to declare
   * rather than a hook to write, as `unknownWork` is.
   */
  readsOnce?: true;

  /**
   * Every output element is computed from the element of each input at its own
   * position, after broadcasting: the elementwise operations, a cast, the
   * identity family. Such an operation after a contraction is work on the
   * finished result, which is how a plan recognises a task's epilogue
   * (`core/plan/steps.ts`).
   */
  pointwise?: true;

  /**
   * A single-input operation that moves data without computing, and reads one
   * exact box of its input for any one box of its output: a permutation, a
   * unit-stride slice, a broadcast. A function where that depends on the
   * attributes. After a contraction such an operation rearranges the finished
   * result, so a plan walks through it to the contraction as it does through
   * a pointwise one (`core/plan/steps.ts`). An operation whose output box can
   * read nothing (a pad) or several boxes (a reshape, a strided slice) does
   * not declare it.
   */
  boxToBox?: true | ((ctx: OpCtx) => boolean);

  /**
   * This operation's arithmetic is not known, so no total may span it. Different
   * from returning zero, which is what data movement legitimately costs: a
   * barrier's zero added to the upper bounds around it would be neither a
   * ceiling nor a floor (SYSTEM.md §Barriers).
   */
  unknownWork?: boolean;

  /**
   * The operation does no arithmetic: each output element is a copy of an input
   * element, a constant (a pad), or a cast of one element: a permutation, a
   * reshape, a slice, a concatenation, a broadcast, a gather. Its FLOPs are zero
   * by definition rather than by shape, which is why this is declared and not
   * read off `flopsPerElement`: a reduction over an axis of one also costs zero.
   * A cone row counts the operations between a tensor and the tile with and
   * without these (`core/reach.ts`). A barrier does not declare it: its work is
   * unknown, not absent.
   */
  movesData?: true;

  /**
   * What the operation computes inside itself that a kernel holds and that is no tensor of
   * the graph, in words that follow "without": `the scores of causal attention`. No figure
   * of bytes has it, and the surfaces that state a task's memory say so.
   */
  holdsInside?: string;

  /**
   * How the output's storage relates to the input's. A `Layout` says the output
   * can be a view over the input's buffer, and which layout it has; `"copy"` says
   * it cannot be given the input's layout (a reshape of transposed data), so the
   * output is written row-major. Omitted means the operation computes its
   * output. This is what a view could be, not a claim about any runtime.
   */
  layout?(ctx: OpCtx, input: Layout): Layout | "copy";

  /**
   * The operation's iteration domain (`core/iteration.ts`): its loop axes and
   * how each operand and the output are addressed from them.
   *
   * Declared by operations whose arithmetic is a loop nest over terms - the
   * contractions. It is what lets a plan divide a reduction into steps: a step
   * is a box of the domain narrower than a reduced axis, which `backward`
   * cannot state because it always takes the reduction whole.
   *
   * An operation that declares it must agree with its own hooks: `backward` of
   * an output box is the projection of `iterationBoxOfOutput`, `coaccess` of an
   * operand box the projection of `iterationBoxOfInput`, and `multiplicity`
   * the fibre. `tests/corpus/iteration.test.ts` holds every declaring
   * operation to that, and checks a narrower box against the terms themselves.
   */
  iteration?(ctx: OpCtx): IterationDomain;

  /**
   * FLOPs of the terms in one box of the iteration domain. Required with
   * `iteration`. Over a box that spans the reduced axes it equals
   * `flopsPerElement` times the volume of the box's output projection, and
   * disjoint boxes add.
   */
  flopsForIteration?(iterBox: Box, ctx: OpCtx): number;

  /**
   * One sentence naming the dependency constraint this operation imposes on the
   * current cone - the thing a reader would need to know before trying to fuse
   * or tile across it - or null when it constrains nothing worth saying, the
   * common case. It must describe what the given regions actually contain and
   * never assert a general property the current cone does not exhibit.
   */
  dependencyNote?(ctx: NoteCtx): DependencyNoteDraft | null;
}

/**
 * How an operation states its arithmetic: exactly one of `flopsPerElement`
 * (uniform work per distinct output element, times the region's `count`) or
 * `flopsForRegion` (outputs that share nonlocal work, such as softmax,
 * normalization and scans). Data-movement operations return 0.
 */
type FlopsHook =
  | {
      flopsPerElement(outSlot: number, ctx: OpCtx): number;
      flopsForRegion?: never;
    }
  | {
      flopsForRegion(outSlot: number, outRegion: Region, ctx: OpCtx): number;
      flopsPerElement?: never;
    };

export type OpSpec = OpSpecHooks & FlopsHook;

/**
 * Require all inputs to share one dtype and apply it to every inferred output.
 *
 * Correct for the ops that move data rather than compute with it: a `concat` of
 * an fp16 and an fp32 tensor has no single representation to produce, and the
 * author almost certainly meant to convert one of them. For single-input ops this
 * is simply "carry the dtype through". Compute ops use `promotingDTypeOutputs`.
 */
export function uniformDTypeOutputs(op: string) {
  return (inDTypes: DType[], _attrs: Attrs, outShapes: number[][]): DType[] => {
    const dtype = inDTypes[0];
    if (!dtype) throw new Error(`${op}: expected at least one input dtype`);
    const mismatch = inDTypes.find((candidate) => candidate !== dtype);
    if (mismatch)
      throw new Error(
        `${op}: input dtypes must match, got [${inDTypes.join(", ")}]` +
          ` - insert an astype(...) to choose the one you want`
      );
    return outShapes.map(() => dtype);
  };
}

/**
 * Promote across inputs and apply the result to every output.
 *
 * For operations that compute a value from several tensors, where mixing
 * precisions is ordinary practice rather than a mistake. See `promoteDType` for
 * the lattice and why `f16` with `bf16` widens to `f32`.
 */
export function promotingDTypeOutputs(op: string) {
  return (inDTypes: DType[], _attrs: Attrs, outShapes: number[][]): DType[] => {
    if (!inDTypes.length) throw new Error(`${op}: expected at least one input dtype`);
    const dtype = promoteDTypes(inDTypes);
    return outShapes.map(() => dtype);
  };
}

/** Require floating-point operands, then promote within the float family. */
export function floatingDTypeOutputs(op: string) {
  return (inDTypes: DType[], _attrs: Attrs, outShapes: number[][]): DType[] => {
    if (!inDTypes.length) throw new Error(`${op}: expected at least one input dtype`);
    const invalid = inDTypes.find((dtype) => dtypeFamily(dtype) !== "float");
    if (invalid)
      throw new Error(`${op}: expected floating-point inputs, got [${inDTypes.join(", ")}]`);
    const dtype = promoteDTypes(inDTypes);
    return outShapes.map(() => dtype);
  };
}
