import { axis, dtype, oneOf, padWidth, permutation, shape, sliceBounds, splitSizes as splitSizesKind } from "./kinds";
import { DType } from "../dtypes";
import { Box, Interval, Region, canonicalize, empty, fromBox, iv } from "../region";
import { resolveShape, Shape } from "../shapes";
import {
  broadcastBackwardBox,
  broadcastFanOut,
  broadcastForwardBox,
  broadcastOracleIndex,
} from "./elementwise";
import { normAxis } from "./reduce";
import { OpCtx, OpSpec, SymEquality, uniformDTypeOutputs } from "./types";
import { limitsOf } from "./limits";
import { broadcastAxisNames, firstNamedAxis, sameAxisNames } from "./axis-names";
import { sameSymShape } from "./sym-shape";
import { Sym } from "../shapes";
import { symSum } from "../dim-algebra";
import { separableTally, type Step, uniformTally } from "../tally";

const zero = () => 0;

/** Cartesian product of per-axis interval lists into boxes. */
export function productBoxes(perAxis: Interval[][]): Box[] {
  let boxes: Box[] = [[]];
  for (const list of perAxis) {
    const next: Box[] = [];
    for (const b of boxes) for (const I of list) next.push([...b, { ...I }]);
    boxes = next;
  }
  return boxes;
}

function mergeIntervalList(list: Interval[]): Interval[] {
  const s = list.filter((I) => I.hi > I.lo).sort((a, b) => a.lo - b.lo);
  const out: { lo: number; hi: number }[] = [];
  for (const I of s) {
    const last = out[out.length - 1];
    if (last && I.lo <= last.hi) last.hi = Math.max(last.hi, I.hi);
    else out.push({ ...I });
  }
  return out;
}

// ---------------------------------------------------------------- transpose

export const transposeOp: OpSpec = {
  name: "permute_dims",
  attrs: { perm: permutation() },
  arity: { inputs: 1, outputs: 1 },
  inferAxisNames: (inNames, ctx) => [
    (ctx.attrs as { perm: number[] }).perm.map((axis) => inNames[0][axis]),
  ],
  inferSymShapes: (inSyms, ctx) => [
    (ctx.attrs as { perm: number[] }).perm.map((axis) => inSyms[0][axis]),
  ],
  inferDTypes: uniformDTypeOutputs("permute_dims"),
  inferShapes: (inShapes, attrs) => {
    const perm = attrs.perm as number[];
    const sh = inShapes[0];
    if (perm.length !== sh.length || [...perm].sort((x, y) => x - y).some((v, i) => v !== i))
      throw new Error(`permute_dims: bad perm [${perm}] for rank ${sh.length}`);
    return [perm.map((p) => sh[p])];
  },
  backward: (_s, outBox, ctx) => {
    const perm = ctx.attrs.perm as number[];
    const inBox: { lo: number; hi: number }[] = new Array(perm.length);
    perm.forEach((p, i) => (inBox[p] = { ...outBox[i] }));
    return [fromBox(inBox)];
  },
  forward: (_s, inBox, ctx) => {
    const perm = ctx.attrs.perm as number[];
    return [fromBox(perm.map((p) => ({ ...inBox[p] })))];
  },
  oracleDeps: (_s, outIndex, ctx) => {
    const perm = ctx.attrs.perm as number[];
    const inIdx: number[] = new Array(perm.length);
    perm.forEach((p, i) => (inIdx[p] = outIndex[i]));
    return [[inIdx]];
  },
  readsOnce: true,
  boxToBox: true,
  // New strides over the same buffer: the storage order is unchanged, and
  // only the names of its axes move. Output axis `i` is input axis `perm[i]`,
  // so each stored input axis is renamed to the output axis that reads it.
  // Composing orders rather than flagging "strided" is what brings a transpose
  // followed by its inverse back to row-major.
  layout: (ctx, input) => {
    if (input === "strided") return "strided";
    const perm = ctx.attrs.perm as number[];
    return { order: input.order.map((axis) => perm.indexOf(axis)) };
  },
  flopsFor: zero,
  flopsPerElement: zero,
};

// -------------------------------------------------------------------- slice

type SliceAttrs = { starts: number[]; stops: number[]; steps: number[] };

export const sliceOp: OpSpec = {
  name: "slice",
  attrs: {
    starts: sliceBounds({ part: "start" }),
    stops: sliceBounds({ part: "stop" }),
    steps: sliceBounds({ part: "step" }),
  },
  arity: { inputs: 1, outputs: 1 },
  inferAxisNames: sameAxisNames,
  inferDTypes: uniformDTypeOutputs("slice"),
  inferShapes: (inShapes, attrs) => {
    const { starts, stops, steps } = attrs as SliceAttrs;
    const sh = inShapes[0];
    for (const [name, values] of Object.entries({ starts, stops, steps }))
      if (values.length !== sh.length)
        throw new Error(`slice: ${name} has length ${values.length}, expected rank ${sh.length}`);
    return [
      sh.map((e, ax) => {
        const stop = Math.min(stops[ax], e);
        return Math.max(0, Math.ceil((stop - starts[ax]) / steps[ax]));
      }),
    ];
  },
  backward: (_s, outBox, ctx) => {
    const { starts, steps } = ctx.attrs as SliceAttrs;
    const perAxis: Interval[][] = [];
    let stridedCombos = 1;
    outBox.forEach((I, ax) => {
      if (steps[ax] === 1) {
        perAxis.push([iv(starts[ax] + I.lo, starts[ax] + I.hi)]);
      } else {
        perAxis.push([]); // filled below
        stridedCombos *= Math.max(0, I.hi - I.lo);
      }
    });
    let inexact = false;
    outBox.forEach((I, ax) => {
      if (steps[ax] === 1) return;
      if (stridedCombos <= limitsOf(ctx).stridedEnum) {
        const list: Interval[] = [];
        for (let o = I.lo; o < I.hi; o++) {
          const i = starts[ax] + o * steps[ax];
          list.push(iv(i, i + 1));
        }
        perAxis[ax] = list;
      } else {
        inexact = true;
        perAxis[ax] = [iv(starts[ax] + I.lo * steps[ax], starts[ax] + (I.hi - 1) * steps[ax] + 1)];
      }
    });
    if (perAxis.some((l) => l.length === 0)) return [empty(outBox.length)];
    const r = canonicalize({ boxes: productBoxes(perAxis), exact: !inexact, reasons: inexact ? ["strided slice"] : [] });
    return [r];
  },
  forward: (_s, inBox, ctx) => {
    const { starts, stops, steps } = ctx.attrs as SliceAttrs;
    const outShape = ctx.outShapes[0];
    const b: { lo: number; hi: number }[] = [];
    for (let ax = 0; ax < inBox.length; ax++) {
      const start = starts[ax], step = steps[ax];
      const stop = Math.min(stops[ax], ctx.inShapes[0][ax]);
      const lo = Math.max(inBox[ax].lo, start);
      const hi = Math.min(inBox[ax].hi, stop);
      if (hi <= lo) return [empty(outShape.length)];
      const oLo = Math.ceil((lo - start) / step);
      const oHi = Math.floor((hi - 1 - start) / step) + 1;
      if (oHi <= oLo) return [empty(outShape.length)];
      b.push(iv(oLo, Math.min(oHi, outShape[ax])));
    }
    return [fromBox(b)];
  },
  oracleDeps: (_s, outIndex, ctx) => {
    const { starts, steps } = ctx.attrs as SliceAttrs;
    return [[outIndex.map((o, ax) => starts[ax] + o * steps[ax])]];
  },
  readsOnce: true,
  // A stride above one reads separate elements, not a box.
  boxToBox: (ctx) => (ctx.attrs as SliceAttrs).steps.every((step) => step === 1),
  // An offset and new strides over the input's buffer.
  layout: () => "strided",
  flopsFor: zero,
  flopsPerElement: zero,
};

// ---------------------------------------------------------------------- pad

type PadAttrs = { pads: [number, number][]; mode: "constant" | "reflect" | "edge" };

/** Per-axis input indices an output index depends on; null => padding constant (no dep). */
function padAxisPreimage(o: number, lo: number, n: number, mode: PadAttrs["mode"]): number | null {
  const j = o - lo;
  if (j >= 0 && j < n) return j;
  if (mode === "constant") return null;
  if (mode === "edge") return j < 0 ? 0 : n - 1;
  return j < 0 ? -j : 2 * n - 2 - j; // reflect
}

export const padOp: OpSpec = {
  name: "pad",
  attrs: {
    pads: padWidth(),
    mode: oneOf(["constant", "reflect", "edge"], { default: "constant" }),
  },
  arity: { inputs: 1, outputs: 1 },
  inferAxisNames: sameAxisNames,
  inferDTypes: uniformDTypeOutputs("pad"),
  inferShapes: (inShapes, attrs) => {
    const { pads, mode } = attrs as PadAttrs;
    const sh = inShapes[0];
    if (pads.length !== sh.length) throw new Error("pad: pads rank mismatch");
    if (mode === "edge")
      sh.forEach((extent, axis) => {
        if (extent === 0 && pads[axis].some((width) => width > 0))
          throw new Error(`pad edge: cannot extend empty axis ${axis}`);
      });
    if (mode === "reflect")
      sh.forEach((e, ax) => {
        if (pads[ax][0] > e - 1 || pads[ax][1] > e - 1)
          throw new Error(`pad reflect: pad ${pads[ax]} too large for extent ${e}`);
      });
    return [sh.map((e, ax) => e + pads[ax][0] + pads[ax][1])];
  },
  backward: (_s, outBox, ctx) => {
    const { pads, mode } = ctx.attrs as PadAttrs;
    const inShape = ctx.inShapes[0];
    const perAxis: Interval[][] = [];
    for (let ax = 0; ax < inShape.length; ax++) {
      const [lo] = pads[ax];
      const n = inShape[ax];
      const { lo: o0, hi: o1 } = outBox[ax];
      const list: Interval[] = [];
      // interior
      const a = Math.max(o0, lo) - lo;
      const b = Math.min(o1, lo + n) - lo;
      if (b > a) list.push(iv(a, b));
      // left pad segment [o0, min(o1, lo))
      const l1 = Math.min(o1, lo);
      if (l1 > o0) {
        if (mode === "edge") list.push(iv(0, 1));
        else if (mode === "reflect") list.push(iv(lo - (l1 - 1), lo - o0 + 1));
      }
      // right pad segment [max(o0, lo+n), o1)
      const r0 = Math.max(o0, lo + n);
      if (o1 > r0) {
        if (mode === "edge") list.push(iv(n - 1, n));
        else if (mode === "reflect")
          list.push(iv(2 * n - 2 - (o1 - 1 - lo), 2 * n - 2 - (r0 - lo) + 1));
      }
      const merged = mergeIntervalList(list);
      if (merged.length === 0) return [empty(inShape.length)];
      perAxis.push(merged);
    }
    return [canonicalize({ boxes: productBoxes(perAxis), exact: true, reasons: [] })];
  },
  forward: (_s, inBox, ctx) => {
    const { pads, mode } = ctx.attrs as PadAttrs;
    const inShape = ctx.inShapes[0];
    const perAxis: Interval[][] = [];
    for (let ax = 0; ax < inShape.length; ax++) {
      const [lo, hi] = pads[ax];
      const n = inShape[ax];
      const { lo: i0, hi: i1 } = inBox[ax];
      const list: Interval[] = [iv(i0 + lo, i1 + lo)];
      if (mode === "edge") {
        if (i0 === 0 && lo > 0) list.push(iv(0, lo));
        if (i1 === n && hi > 0) list.push(iv(lo + n, lo + n + hi));
      } else if (mode === "reflect") {
        // left-pad outputs o in [0, lo): source i = lo - o, i.e. i in [1, lo]
        const la = Math.max(i0, 1);
        const lb = Math.min(i1, lo + 1);
        if (lb > la) list.push(iv(lo - (lb - 1), lo - la + 1));
        // right-pad outputs o in [lo+n, lo+n+hi): source i = 2n-2-(o-lo), i in [n-1-hi, n-1)
        const ra = Math.max(i0, n - 1 - hi);
        const rb = Math.min(i1, n - 1);
        if (rb > ra) list.push(iv(2 * n - 2 - (rb - 1) + lo, 2 * n - 2 - ra + lo + 1));
      }
      perAxis.push(mergeIntervalList(list));
    }
    return [canonicalize({ boxes: productBoxes(perAxis), exact: true, reasons: [] })];
  },
  oracleDeps: (_s, outIndex, ctx) => {
    const { pads, mode } = ctx.attrs as PadAttrs;
    const inShape = ctx.inShapes[0];
    const idx: number[] = [];
    for (let ax = 0; ax < inShape.length; ax++) {
      const v = padAxisPreimage(outIndex[ax], pads[ax][0], inShape[ax], mode);
      if (v === null) return [[]]; // constant padding: no dependency
      idx.push(v);
    }
    return [[idx]];
  },
  /* Per axis, the interior reads each element once and a padded segment reads
     according to the mode: edge reads the edge element once per padded
     position, reflect reads a mirrored run once more, and constant reads
     nothing. The axes are independent, so the counts multiply. */
  multiplicity: (_s, outBox, _inSlot, ctx) => {
    const { pads, mode } = ctx.attrs as PadAttrs;
    const inShape = ctx.inShapes[0];
    const perAxis: Step[][] = inShape.map((n, ax) => {
      const [lo] = pads[ax];
      const { lo: o0, hi: o1 } = outBox[ax];
      const steps: Step[] = [];
      const a = Math.max(o0, lo) - lo;
      const b = Math.min(o1, lo + n) - lo;
      if (b > a) steps.push({ lo: a, hi: b, count: 1 });
      const l1 = Math.min(o1, lo);
      if (l1 > o0) {
        if (mode === "edge") steps.push({ lo: 0, hi: 1, count: l1 - o0 });
        else if (mode === "reflect") steps.push({ lo: lo - (l1 - 1), hi: lo - o0 + 1, count: 1 });
      }
      const r0 = Math.max(o0, lo + n);
      if (o1 > r0) {
        if (mode === "edge") steps.push({ lo: n - 1, hi: n, count: o1 - r0 });
        else if (mode === "reflect")
          steps.push({ lo: 2 * n - 2 - (o1 - 1 - lo), hi: 2 * n - 2 - (r0 - lo) + 1, count: 1 });
      }
      return steps;
    });
    return separableTally(perAxis, limitsOf(ctx).tallyPieces);
  },
  flopsFor: zero,
  flopsPerElement: zero,
};

// ------------------------------------------------------------ concat / split

export const concatOp: OpSpec = {
  name: "concat",
  attrs: { axis: axis({ default: 0 }) },
  arity: { inputs: { min: 1 }, outputs: 1 },
  inferAxisNames: (inNames, ctx) => [firstNamedAxis(inNames, ctx.outShapes[0].length)],
  inferSymShapes: (inSyms, ctx) => {
    const axis = normAxis(ctx.attrs.axis as number, ctx.inShapes[0].length);
    const joined = inSyms.map((sym) => sym[axis]);
    return [
      inSyms[0].map((_sym, ax) =>
        // `P+T` is a true statement about the joined axis, and one the
        // dimension grammar can read back. It is only worth writing when a
        // symbol is what met there; a sum of literals is just a literal.
        ax === axis
          ? joined.some((s) => typeof s === "string")
            ? joined.join("+")
            : ctx.outShapes[0][ax]
          : inSyms.map((syms) => syms[ax]).find((sym) => typeof sym === "string") ??
            ctx.outShapes[0][ax]
      ),
    ];
  },
  // Every axis but the joined one is shared by all the inputs. Each pair is
  // compared, so an input of unknown extent does not hide two that differ.
  symEqualities: (inSyms, ctx) => {
    const axis = normAxis(ctx.attrs.axis as number, ctx.inShapes[0].length);
    const equalities: SymEquality[] = [];
    for (let slot = 1; slot < inSyms.length; slot++)
      for (let prior = 0; prior < slot; prior++)
        inSyms[slot].forEach((sym, ax) => {
          if (ax !== axis)
            equalities.push({
              left: inSyms[prior][ax],
              right: sym,
              what: `axis ${ax} of input ${prior} and input ${slot}`,
              input: slot,
            });
        });
    return equalities;
  },
  inferDTypes: uniformDTypeOutputs("concat"),
  inferShapes: (inShapes, attrs) => {
    const rank = inShapes[0].length;
    const ax = normAxis(attrs.axis as number, rank);
    inShapes.forEach((shape, slot) => {
      if (shape.length !== rank)
        throw new Error(
          `concat: input ${slot} has rank ${shape.length}, expected rank ${rank}`
        );
    });
    const out = inShapes[0].slice();
    out[ax] = inShapes.reduce((a, s) => a + s[ax], 0);
    inShapes.forEach((s) => {
      s.forEach((e, i) => {
        if (i !== ax && e !== out[i]) throw new Error(`concat: shape mismatch on axis ${i}`);
      });
    });
    return [out];
  },
  backward: (_s, outBox, ctx) => {
    const ax = normAxis(ctx.attrs.axis as number, ctx.inShapes[0].length);
    const regions: Region[] = [];
    let ofs = 0;
    for (const sh of ctx.inShapes) {
      const lo = Math.max(outBox[ax].lo, ofs);
      const hi = Math.min(outBox[ax].hi, ofs + sh[ax]);
      if (hi <= lo) regions.push(empty(sh.length));
      else {
        const b = outBox.map((I, i) => (i === ax ? iv(lo - ofs, hi - ofs) : { ...I }));
        regions.push(fromBox(b));
      }
      ofs += sh[ax];
    }
    return regions;
  },
  forward: (inSlot, inBox, ctx) => {
    const ax = normAxis(ctx.attrs.axis as number, ctx.inShapes[0].length);
    let ofs = 0;
    for (let i = 0; i < inSlot; i++) ofs += ctx.inShapes[i][ax];
    const b = inBox.map((I, i) => (i === ax ? iv(I.lo + ofs, I.hi + ofs) : { ...I }));
    return [fromBox(b)];
  },
  oracleDeps: (_s, outIndex, ctx) => {
    const ax = normAxis(ctx.attrs.axis as number, ctx.inShapes[0].length);
    const deps: number[][][] = ctx.inShapes.map(() => []);
    let ofs = 0;
    for (let k = 0; k < ctx.inShapes.length; k++) {
      const e = ctx.inShapes[k][ax];
      if (outIndex[ax] >= ofs && outIndex[ax] < ofs + e) {
        const idx = outIndex.slice();
        idx[ax] -= ofs;
        deps[k].push(idx);
        break;
      }
      ofs += e;
    }
    return deps;
  },
  readsOnce: true,
  /* Nothing is ever combined: each output element comes from exactly one
     operand, so a concat places its inputs side by side rather than mixing
     them. Empty is the answer, and a useful one - it says a kernel can write
     the pieces independently. */
  coaccess: (_slot, _box, otherSlot, ctx) => empty(ctx.inShapes[otherSlot].length),
  oracleTerms: (_s, outIndex, ctx) => {
    const ax = normAxis(ctx.attrs.axis as number, ctx.inShapes[0].length);
    let ofs = 0;
    for (let k = 0; k < ctx.inShapes.length; k++) {
      const e = ctx.inShapes[k][ax];
      if (outIndex[ax] >= ofs && outIndex[ax] < ofs + e) {
        const idx = outIndex.slice();
        idx[ax] -= ofs;
        return [ctx.inShapes.map((_sh, slot) => (slot === k ? idx : null))];
      }
      ofs += e;
    }
    return [];
  },
  flopsFor: zero,
  flopsPerElement: zero,
};

/** Each output's extent along the cut axis - the sizes, already resolved. The
 *  attribute is only needed to infer shapes; every later pass reads the shapes
 *  it produced, so a symbolic `sizes` costs those passes nothing. */
const splitSizes = (ctx: OpCtx, axis: number): number[] =>
  ctx.outShapes.map((out) => out[axis]);

export const splitOp: OpSpec = {
  name: "split",
  attrs: {
    axis: axis({ default: 0 }),
    // Symbolic like `reshape` and `broadcast_to`: `sizes=[H*D, KVH*D]` is the point of
    // writing a fused projection with named dimensions at all.
    sizes: splitSizesKind({ axisAttr: "axis" }),
  },
  arity: { inputs: 1, outputs: { min: 1 } },
  inferAxisNames: (inNames, ctx) => ctx.outShapes.map(() => inNames[0].slice()),
  // Only the axis being cut changes, and it becomes the size written for it.
  inferSymShapes: (inSyms, ctx) => {
    const axis = normAxis(ctx.attrs.axis as number, ctx.inShapes[0].length);
    const sizes = ctx.attrs.sizes as Shape;
    return ctx.outShapes.map((_out, slot) =>
      inSyms[0].map((sym, ax) => (ax === axis ? sizes[slot] : sym))
    );
  },
  symEqualities: (inSyms, ctx) => {
    const axis = normAxis(ctx.attrs.axis as number, ctx.inShapes[0].length);
    return [
      {
        left: symSum(ctx.attrs.sizes as Shape),
        right: inSyms[0][axis],
        what: `the sum of sizes and axis ${axis} of the input`,
        attribute: "sizes",
      },
    ];
  },
  validateArity: (_inputCount, outputCount, attrs) => {
    const sizeCount = (attrs.sizes as Shape).length;
    if (outputCount !== sizeCount)
      throw new Error(
        `sizes declares ${sizeCount} outputs, got ${outputCount}`
      );
  },
  inferDTypes: uniformDTypeOutputs("split"),
  inferShapes: (inShapes, attrs, params) => {
    const sh = inShapes[0];
    const ax = normAxis(attrs.axis as number, sh.length);
    const sizes = resolveShape(attrs.sizes as Shape, params ?? {});
    if (sizes.some((s) => s < 1))
      throw new Error(`split: sizes [${sizes}] must each be at least one element`);
    if (sizes.reduce((a, b) => a + b, 0) !== sh[ax])
      throw new Error(`split: sizes [${sizes}] don't sum to extent ${sh[ax]}`);
    return sizes.map((s) => sh.map((e, i) => (i === ax ? s : e)));
  },
  backward: (outSlot, outBox, ctx) => {
    const ax = normAxis(ctx.attrs.axis as number, ctx.inShapes[0].length);
    const ofs = splitSizes(ctx, ax).slice(0, outSlot).reduce((a, b) => a + b, 0);
    const b = outBox.map((I, i) => (i === ax ? iv(I.lo + ofs, I.hi + ofs) : { ...I }));
    return [fromBox(b)];
  },
  forward: (_s, inBox, ctx) => {
    const ax = normAxis(ctx.attrs.axis as number, ctx.inShapes[0].length);
    const sizes = splitSizes(ctx, ax);
    const out: Region[] = [];
    let ofs = 0;
    for (const s of sizes) {
      const lo = Math.max(inBox[ax].lo, ofs);
      const hi = Math.min(inBox[ax].hi, ofs + s);
      if (hi <= lo) out.push(empty(inBox.length));
      else out.push(fromBox(inBox.map((I, i) => (i === ax ? iv(lo - ofs, hi - ofs) : { ...I }))));
      ofs += s;
    }
    return out;
  },
  oracleDeps: (outSlot, outIndex, ctx) => {
    const ax = normAxis(ctx.attrs.axis as number, ctx.inShapes[0].length);
    const ofs = splitSizes(ctx, ax).slice(0, outSlot).reduce((a, b) => a + b, 0);
    const idx = outIndex.slice();
    idx[ax] += ofs;
    return [[idx]];
  },
  readsOnce: true,
  flopsFor: zero,
  flopsPerElement: zero,
};

// ------------------------------------------------------------------- expand

export const expandOp: OpSpec = {
  name: "broadcast_to",
  attrs: { shape: shape() },
  arity: { inputs: 1, outputs: 1 },
  inferAxisNames: (inNames, ctx) => [
    broadcastAxisNames(inNames, ctx.inShapes, ctx.outShapes[0]),
  ],
  // The requested shape is the author's own statement of the result.
  inferSymShapes: (_inSyms, ctx) => {
    const target = ctx.attrs.shape as Sym[];
    return [ctx.outShapes[0].map((extent, axis) => target[axis] ?? extent)];
  },
  // An input axis is either 1, and stretched, or already the target extent.
  symEqualities: (inSyms, ctx) => {
    const target = ctx.attrs.shape as Sym[];
    const off = target.length - inSyms[0].length;
    return inSyms[0].map((sym, ax): SymEquality => ({
      left: sym,
      right: target[ax + off],
      what: `input axis ${ax} and shape axis ${ax + off}`,
      attribute: "shape",
      orOne: "left",
    }));
  },
  inferDTypes: uniformDTypeOutputs("broadcast_to"),
  inferShapes: (inShapes, attrs, params) => {
    const target = resolveShape(attrs.shape as (string | number)[], params ?? {});
    const inSh = inShapes[0];
    const off = target.length - inSh.length;
    if (off < 0) throw new Error("broadcast_to: target rank below input rank");
    inSh.forEach((e, i) => {
      if (e !== 1 && e !== target[i + off])
        throw new Error(`broadcast_to: cannot broadcast extent ${e} to ${target[i + off]}`);
    });
    return [target];
  },
  backward: (_s, outBox, ctx) => [fromBox(broadcastBackwardBox(outBox, ctx.inShapes[0]))],
  forward: (_s, inBox, ctx) => [
    fromBox(broadcastForwardBox(inBox, ctx.inShapes[0], ctx.outShapes[0])),
  ],
  oracleDeps: (_s, outIndex, ctx) => [[broadcastOracleIndex(outIndex, ctx.inShapes[0])]],
  multiplicity: (_s, outBox, _inSlot, ctx) => {
    const sh = ctx.inShapes[0];
    return uniformTally(fromBox(broadcastBackwardBox(outBox, sh)), broadcastFanOut(outBox, sh));
  },
  boxToBox: true,
  // A broadcast is a zero stride on each expanded axis.
  layout: () => "strided",
  flopsFor: zero,
  flopsPerElement: zero,
};

// ---------------------------------------------------------- identity family

export function identityLike(name: string): OpSpec {
  return {
    name,
    attrs: {},
    arity: { inputs: 1, outputs: 1 },
    inferAxisNames: sameAxisNames,
    inferSymShapes: sameSymShape,
    inferDTypes: uniformDTypeOutputs(name),
    inferShapes: (inShapes) => [inShapes[0].slice()],
    backward: (_s, outBox) => [fromBox(outBox.map((I) => ({ ...I })))],
    forward: (_s, inBox) => [fromBox(inBox.map((I) => ({ ...I })))],
    oracleDeps: (_s, outIndex) => [[outIndex.slice()]],
    readsOnce: true,
    pointwise: true,
    flopsFor: zero,
    flopsPerElement: zero,
  };
}

export const castOp: OpSpec = {
  ...identityLike("astype"),
  attrs: { dtype: dtype() },
  inferDTypes: (_inDTypes, attrs, outShapes) =>
    outShapes.map(() => attrs.dtype as DType),
};
