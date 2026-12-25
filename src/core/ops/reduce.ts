import { axes, bool, oneOf } from "./kinds";
import { coversAxisFully, fromBox, iv } from "../region";
import { DependencyNoteDraft, OpCtx, OpSpec, NoteCtx } from "./types";
import { dtypeFamily } from "../dtypes";
import { axisWord } from "./axis-names";
import { ELEMENTWISE_FNS } from "./elementwise";

type RAttrs = { fn: string; axes: number[]; keepdim: boolean };

const attrs = (ctx: OpCtx) => ctx.attrs as RAttrs;

/** A reduction collapses its axes, so an output tile spans them entirely. */
function reduceDependencyNote(ctx: NoteCtx): DependencyNoteDraft | null {
  const region = ctx.inRegions[0];
  if (!region) return null;
  const shape = ctx.inShapes[0];
  const attrs = ctx.attrs as RAttrs;
  const axes = attrs.axes;
  const full = axes.filter((axis) => coversAxisFully(region, axis, shape[axis]));
  if (!full.length) return null;
  const word = (axis: number) => axisWord(ctx.inAxisNames[0], ctx.inDims[0], axis);
  const list = full.map((axis) => `${word(axis)} (${shape[axis]} wide)`).join(", ");
  const listed = full.map(word).join(", ");
  const one = full.length === 1;
  return {
    key: `reduce:${attrs.fn}:${full.join(",")}`,
    subject: ctx.outNames[0],
    severity: 3,
    flags: [
      {
        tensorId: ctx.inIds[0],
        text: `full ${one ? `axis ${word(full[0])}` : `axes ${listed}`} - reduced, needs an accumulator`,
      },
    ],
    summary: `${ctx.outNames[0]} reduces ${ctx.inNames[0]} over ${one ? "axis" : "axes"} ${listed}`,
    text:
      `${attrs.fn} reduces ${ctx.inNames[0]} over ${one ? "axis" : "axes"} ${list}, so one ` +
      `element of ${ctx.outNames[0]} depends on every element along ${one ? "it" : "them"}. ` +
      `Tiling ${ctx.inNames[0]} across ${one ? "that axis" : "those axes"} requires a ` +
      `partial-result accumulator.`,
  };
}

export const reduceOp: OpSpec = {
  name: "reduce",
  displayName: (attrs) => attrs.fn as string,
  dependencyNote: reduceDependencyNote,
  attrs: {
    fn: oneOf(["sum", "max", "min", "mean", "prod", "logsumexp"]),
    // A reduce over no axes returns its input unchanged, which is never what
    // the author meant by writing a reduction.
    axes: axes({ all: true }),
    keepdim: bool({ default: false }),
  },
  arity: { inputs: 1, outputs: 1 },
  inferSymShapes: (inSyms, ctx) => {
    const { axes, keepdim } = attrs(ctx);
    // A kept axis is 1 wide, which is a literal, not the symbol it was.
    return [
      keepdim
        ? inSyms[0].map((sym, axis) => (axes.includes(axis) ? 1 : sym))
        : inSyms[0].filter((_, axis) => !axes.includes(axis)),
    ];
  },
  inferAxisNames: (inNames, ctx) => {
    const { axes, keepdim } = attrs(ctx);
    // With keepdim the axis survives at extent 1 and still means what it
    // meant; without it the axis is gone, and so is its name.
    const names = inNames[0];
    return [keepdim ? names.slice() : names.filter((_, axis) => !axes.includes(axis))];
  },
  inferDTypes: (inDTypes, attrs, outShapes) => {
    const dtype = inDTypes[0];
    if (!dtype) throw new Error("reduce: expected one input dtype");
    const fn = (attrs as RAttrs).fn;
    if ((fn === "mean" || fn === "logsumexp") && dtypeFamily(dtype) !== "float")
      throw new Error(`${fn}: expected a floating-point input, got ${dtype}`);
    return outShapes.map(() => dtype);
  },
  inferShapes: (inShapes, a) => {
    const sh = inShapes[0];
    const axes = (a as RAttrs).axes;
    const keep = (a as RAttrs).keepdim;
    const out: number[] = [];
    sh.forEach((e, i) => {
      if (axes.includes(i)) {
        if (keep) out.push(1);
      } else out.push(e);
    });
    return [out];
  },
  backward: (_s, outBox, ctx) => {
    const { axes, keepdim } = attrs(ctx);
    const inShape = ctx.inShapes[0];
    const b: { lo: number; hi: number }[] = [];
    let o = 0;
    for (let ax = 0; ax < inShape.length; ax++) {
      if (axes.includes(ax)) {
        b.push(iv(0, inShape[ax]));
        if (keepdim) o++;
      } else {
        b.push({ ...outBox[o] });
        o++;
      }
    }
    return [fromBox(b)];
  },
  forward: (_s, inBox, ctx) => {
    const { axes, keepdim } = attrs(ctx);
    const b: { lo: number; hi: number }[] = [];
    for (let ax = 0; ax < inBox.length; ax++) {
      if (axes.includes(ax)) {
        if (keepdim) b.push(iv(0, 1));
      } else b.push({ ...inBox[ax] });
    }
    return [fromBox(b)];
  },
  readsOnce: true,
  flopsPerElement: (_slot, ctx) => reduceFlopsPerElement(ctx),
};

/**
 * One combining operation per reduced element, plus what the function does
 * besides combining. `logsumexp` is charged as it is computed without
 * overflow, with the terms softmax is charged for: max, subtract, exp and sum
 * per element, then the log and adding the max back.
 */
function reduceFlopsPerElement(ctx: OpCtx): number {
  const { fn, axes } = attrs(ctx);
  const reduced = axes.reduce((n, axis) => n * ctx.inShapes[0][axis], 1);
  if (fn === "mean") return reduced + 1;
  if (fn === "logsumexp")
    return (3 + ELEMENTWISE_FNS.exp.unitCost) * reduced + ELEMENTWISE_FNS.log.unitCost + 1;
  return reduced;
}
