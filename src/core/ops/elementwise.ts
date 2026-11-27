import { int, oneOf } from "./kinds";
import { Box, empty, fromBox, iv } from "../region";
import { OpCtx, OpSpec } from "./types";
import { DType, dtypeFamily, promoteDTypes } from "../dtypes";
import { broadcastAxisNames } from "./axis-names";
import { broadcastSymEqualities, broadcastSymShape } from "./sym-shape";
import { uniformTally } from "../tally";

/**
 * The elementwise functions this graph understands, with what each one costs
 * and how many operands it takes.
 *
 * This table is the definition, not a convenience: the `fn` kind enumerates its
 * keys, so an unrecognized `fn` is a hard error with a did-you-mean rather than
 * a silently accepted string that quietly costs one FLOP. The DSL's call-name
 * sugar reads the same table, so the two cannot drift.
 *
 * `unitCost` is the cost of applying the function once per output element,
 * beyond the `inputs - 1` combining operations. Transcendentals are charged 4,
 * a conventional stand-in for a polynomial approximation rather than a measured
 * figure; what matters is that they are not charged as one add.
 *
 * `maxInputs: null` marks an associative function that may be written n-ary.
 * Non-associative ones are pinned to exactly two operands, so `div(a, b, c)` is
 * rejected instead of silently meaning something.
 */
export type ElementwiseFnSpec = {
  minInputs: number;
  maxInputs: number | null;
  unitCost: number;
  /** `real` operations lift integer/bool operands to the DSL's canonical f32. */
  dtype: "promote" | "real";
};

export const ELEMENTWISE_FNS: Record<string, ElementwiseFnSpec> = {
  // associative binary-or-more
  add: { minInputs: 2, maxInputs: null, unitCost: 0, dtype: "promote" },
  multiply: { minInputs: 2, maxInputs: null, unitCost: 0, dtype: "promote" },
  maximum: { minInputs: 2, maxInputs: null, unitCost: 0, dtype: "promote" },
  minimum: { minInputs: 2, maxInputs: null, unitCost: 0, dtype: "promote" },
  // strictly binary
  subtract: { minInputs: 2, maxInputs: 2, unitCost: 0, dtype: "promote" },
  divide: { minInputs: 2, maxInputs: 2, unitCost: 0, dtype: "real" },
  pow: { minInputs: 2, maxInputs: 2, unitCost: 4, dtype: "real" },
  // unary
  relu: { minInputs: 1, maxInputs: 1, unitCost: 0, dtype: "promote" },
  negative: { minInputs: 1, maxInputs: 1, unitCost: 0, dtype: "promote" },
  abs: { minInputs: 1, maxInputs: 1, unitCost: 0, dtype: "promote" },
  exp: { minInputs: 1, maxInputs: 1, unitCost: 4, dtype: "real" },
  log: { minInputs: 1, maxInputs: 1, unitCost: 4, dtype: "real" },
  sqrt: { minInputs: 1, maxInputs: 1, unitCost: 4, dtype: "real" },
  rsqrt: { minInputs: 1, maxInputs: 1, unitCost: 4, dtype: "real" },
  sigmoid: { minInputs: 1, maxInputs: 1, unitCost: 4, dtype: "real" },
  tanh: { minInputs: 1, maxInputs: 1, unitCost: 4, dtype: "real" },
  gelu: { minInputs: 1, maxInputs: 1, unitCost: 4, dtype: "real" },
  silu: { minInputs: 1, maxInputs: 1, unitCost: 4, dtype: "real" },
};

export const ELEMENTWISE_FN_NAMES = Object.keys(ELEMENTWISE_FNS) as [string, ...string[]];

function broadcastShapes(shapes: number[][]): number[] {
  const rank = Math.max(...shapes.map((s) => s.length));
  const out: number[] = [];
  for (let i = 0; i < rank; i++) {
    let e = 1;
    for (const s of shapes) {
      const d = s[s.length - rank + i];
      if (d === undefined || d === 1) continue;
      if (e !== 1 && e !== d) throw new Error(`broadcast mismatch: ${e} vs ${d}`);
      e = d;
    }
    out.push(e);
  }
  return out;
}

/** Output box -> input box under NumPy broadcasting (trailing alignment). */
export function broadcastBackwardBox(outBox: Box, inShape: number[]): Box {
  const off = outBox.length - inShape.length;
  return inShape.map((e, ax) => (e === 1 ? iv(0, 1) : { ...outBox[ax + off] }));
}

/** Input box -> output box under NumPy broadcasting. */
export function broadcastForwardBox(inBox: Box, inShape: number[], outShape: number[]): Box {
  const off = outShape.length - inShape.length;
  return outShape.map((e, ax) => {
    if (ax < off) return iv(0, e);
    const inAx = ax - off;
    return inShape[inAx] === 1 ? iv(0, e) : { ...inBox[inAx] };
  });
}

/**
 * How many outputs of the box read each element of a broadcast input: the
 * box's extent on every axis the input is broadcast over, either because it
 * has no such axis or because it holds one element there. Constant across the
 * elements read, which is why a bias or a mask is reused uniformly.
 */
export function broadcastFanOut(outBox: Box, inShape: number[]): number {
  const off = outBox.length - inShape.length;
  let readers = 1;
  outBox.forEach((I, ax) => {
    if (ax < off || inShape[ax - off] === 1) readers *= I.hi - I.lo;
  });
  return readers;
}

export function broadcastOracleIndex(outIndex: number[], inShape: number[]): number[] {
  const off = outIndex.length - inShape.length;
  return inShape.map((e, ax) => (e === 1 ? 0 : outIndex[ax + off]));
}

export const elementwiseOp: OpSpec = {
  name: "elementwise",
  pointwise: true,
  displayName: (attrs) => attrs.fn as string,
  attrs: { fn: oneOf(ELEMENTWISE_FN_NAMES), nary: int({ min: 1 }) },
  arity: { inputs: { min: 1 }, outputs: 1 },
  inferAxisNames: (inNames, ctx) => [
    broadcastAxisNames(inNames, ctx.inShapes, ctx.outShapes[0]),
  ],
  inferSymShapes: (inSyms, ctx, comparison) => [broadcastSymShape(inSyms, ctx, comparison)],
  symEqualities: broadcastSymEqualities,
  validateArity: (inputCount, _outputCount, attrs) => {
    const nary = attrs.nary as number;
    if (nary !== inputCount)
      throw new Error(`nary=${nary} does not match ${inputCount} input${inputCount === 1 ? "" : "s"}`);
    // The function's own arity, which `nary` alone never checked: `relu(a, b)`
    // and `div(a, b, c)` both used to resolve and quietly compute something the
    // author did not write.
    const fn = attrs.fn as string;
    const shape = ELEMENTWISE_FNS[fn];
    if (!shape) return; // unknown fn is already an attribute error
    if (inputCount < shape.minInputs || (shape.maxInputs !== null && inputCount > shape.maxInputs))
      throw new Error(
        `${fn} takes ${
          shape.maxInputs === null
            ? `at least ${shape.minInputs} inputs`
            : shape.minInputs === shape.maxInputs
              ? `exactly ${shape.minInputs} input${shape.minInputs === 1 ? "" : "s"}`
              : `${shape.minInputs} to ${shape.maxInputs} inputs`
        }, got ${inputCount}`
      );
  },
  inferDTypes: (inDTypes, attrs, outShapes) => {
    const fn = attrs.fn as string;
    let dtype: DType = promoteDTypes(inDTypes);
    // Real-valued elementwise functions share one policy: an all-integral
    // input is lifted to f32. Keeping the rule on the function table prevents
    // the accepted names and their dtype semantics from drifting apart.
    if (ELEMENTWISE_FNS[fn]?.dtype === "real" && dtypeFamily(dtype) !== "float")
      dtype = "f32";
    return outShapes.map(() => dtype);
  },
  inferShapes: (inShapes) => [broadcastShapes(inShapes)],
  backward: (_slot, outBox, ctx) =>
    ctx.inShapes.map((sh) => fromBox(broadcastBackwardBox(outBox, sh))),
  forward: (inSlot, inBox, ctx) => [
    fromBox(broadcastForwardBox(inBox, ctx.inShapes[inSlot], ctx.outShapes[0])),
  ],
  oracleDeps: (_slot, outIndex, ctx) =>
    ctx.inShapes.map((sh) => [broadcastOracleIndex(outIndex, sh)]),
  multiplicity: (_slot, outBox, inSlot, ctx) => {
    const sh = ctx.inShapes[inSlot];
    return uniformTally(fromBox(broadcastBackwardBox(outBox, sh)), broadcastFanOut(outBox, sh));
  },
  /* One term per output element, so entanglement is just the same output
     position read on the other operand. A broadcast axis is where this stops
     being the identity: an operand of extent 1 there meets the whole extent. */
  coaccess: (slot, box, otherSlot, ctx) => {
    const out = broadcastForwardBox(box, ctx.inShapes[slot], ctx.outShapes[0]);
    const other = ctx.inShapes[otherSlot];
    if (out.some(({ lo, hi }) => hi <= lo)) return empty(other.length);
    return fromBox(broadcastBackwardBox(out, other));
  },
  coaccessSeparable: true,
  oracleTerms: (_slot, outIndex, ctx) => [
    ctx.inShapes.map((sh) => broadcastOracleIndex(outIndex, sh)),
  ],
  flopsFor: (_slot, outBox, ctx) => {
    let vol = 1;
    for (const I of outBox) vol *= Math.max(0, I.hi - I.lo);
    return vol * elementwiseFlopsPerElement(ctx);
  },
  flopsPerElement: (_slot, ctx) => elementwiseFlopsPerElement(ctx),
};

function elementwiseFlopsPerElement(ctx: OpCtx): number {
  const spec = ELEMENTWISE_FNS[ctx.attrs.fn as string];
  // `inputs - 1` combining operations plus the function's own cost, and never
  // zero: a unary `relu` still touches every element it produces.
  return Math.max(1, ctx.inShapes.length - 1 + (spec?.unitCost ?? 0));
}
