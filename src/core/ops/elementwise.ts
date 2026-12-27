import { oneOf, operandNumbers } from "./kinds";
import { Box, empty, fromBox, iv } from "../region";
import { Attrs, OpCtx, OpSpec } from "./types";
import { DType, dtypeFamily, INTEGER_RANGE, promoteDTypes } from "../dtypes";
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
 * beyond the `operands - 1` combining operations, numbers included. Transcendentals are charged 4,
 * a conventional stand-in for a polynomial approximation rather than a measured
 * figure; what matters is that they are not charged as one add.
 *
 * `maxInputs: null` marks an associative function that may be written n-ary.
 * Non-associative ones are pinned to exactly two operands, so `div(a, b, c)` is
 * rejected instead of silently meaning something.
 */
type ElementwiseFnSpec = {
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

/** The operands written as numbers, by position; null is a tensor. */
const numbersOf = (attrs: Attrs) => attrs.numbers as (number | null)[] | undefined;

/** Why a number cannot stand beside tensors of this dtype, or null. Every float
 * dtype takes any number, rounded as the arithmetic itself is. */
function numberIssue(n: number, dtype: DType): string | null {
  const family = dtypeFamily(dtype);
  if (family === "float") return null;
  const range = INTEGER_RANGE[dtype];
  if (family === "bool" || !Number.isInteger(n) || (range && (n < range[0] || n > range[1])))
    return `is not a value ${dtype} can hold`;
  // The source's digits are read as a double, which has already lost the value.
  return Number.isSafeInteger(n) ? null : "is too large to be read exactly";
}

const ELEMENTWISE_FN_NAMES = Object.keys(ELEMENTWISE_FNS) as [string, ...string[]];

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

export const elementwiseOp: OpSpec = {
  name: "elementwise",
  pointwise: true,
  displayName: (attrs) => attrs.fn as string,
  attrs: { fn: oneOf(ELEMENTWISE_FN_NAMES), numbers: operandNumbers() },
  arity: { inputs: { min: 1 }, outputs: 1 },
  inferAxisNames: (inNames, ctx) => [
    broadcastAxisNames(inNames, ctx.inShapes, ctx.outShapes[0]),
  ],
  inferSymShapes: (inSyms, ctx, comparison) => [broadcastSymShape(inSyms, ctx, comparison)],
  symEqualities: broadcastSymEqualities,
  validateArity: (inputCount, _outputCount, attrs) => {
    // The function's own arity: without this check `relu(a, b)` and
    // `div(a, b, c)` would resolve and compute something the author did not
    // write.
    const fn = attrs.fn as string;
    const shape = ELEMENTWISE_FNS[fn];
    if (!shape) return; // unknown fn is already an attribute error
    const numbers = numbersOf(attrs);
    const places = numbers?.filter((n) => n === null).length ?? inputCount;
    if (places !== inputCount)
      throw new Error(`numbers leaves ${places} operand${places === 1 ? "" : "s"} for tensors, got ${inputCount}`);
    const operandCount = numbers?.length ?? inputCount;
    if (operandCount < shape.minInputs || (shape.maxInputs !== null && operandCount > shape.maxInputs))
      throw new Error(
        `${fn} takes ${
          shape.maxInputs === null
            ? `at least ${shape.minInputs} inputs`
            : shape.minInputs === shape.maxInputs
              ? `exactly ${shape.minInputs} input${shape.minInputs === 1 ? "" : "s"}`
              : `${shape.minInputs} to ${shape.maxInputs} inputs`
        }, got ${operandCount}`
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
    // A number takes the tensors' dtype, as in the Array API, so it widens
    // nothing. Beside integers or bools it must be a value of that dtype.
    else for (const n of numbersOf(attrs) ?? []) {
      const issue = n === null ? null : numberIssue(n, dtype);
      if (issue) throw new Error(`the number ${n} ${issue} - insert an astype(...) to choose the result's dtype`);
    }
    return outShapes.map(() => dtype);
  },
  inferShapes: (inShapes) => [broadcastShapes(inShapes)],
  backward: (_slot, outBox, ctx) =>
    ctx.inShapes.map((sh) => fromBox(broadcastBackwardBox(outBox, sh))),
  forward: (inSlot, inBox, ctx) => [
    fromBox(broadcastForwardBox(inBox, ctx.inShapes[inSlot], ctx.outShapes[0])),
  ],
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
  flopsPerElement: (_slot, ctx) => elementwiseFlopsPerElement(ctx),
};

function elementwiseFlopsPerElement(ctx: OpCtx): number {
  const spec = ELEMENTWISE_FNS[ctx.attrs.fn as string];
  // `operands - 1` combining operations plus the function's own cost, and never
  // zero: a unary `relu` still touches every element it produces.
  return Math.max(1, (numbersOf(ctx.attrs)?.length ?? ctx.inShapes.length) - 1 + (spec?.unitCost ?? 0));
}
