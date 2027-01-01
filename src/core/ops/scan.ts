import { axis, bool } from "./kinds";
import { Box, Region, canonicalize, count, fromBox, iv } from "../region";
import { DependencyNoteDraft, NoteCtx, OpCtx, OpSpec, uniformDTypeOutputs } from "./types";
import { sameAxisNames, axisWord } from "./axis-names";
import { sameSymShape } from "./sym-shape";
import { limitsOf } from "./limits";
import { prefixSteps, separableTally } from "../tally";

type ScanAttrs = { axis: number; reverse: boolean };

const cfg = (ctx: OpCtx) => ctx.attrs as ScanAttrs;

function scanFlops(outRegion: Region, ctx: OpCtx): number {
  const { axis, reverse } = cfg(ctx);
  const extent = ctx.inShapes[0][axis];
  const prefix = canonicalize({
    boxes: outRegion.boxes.map((box) =>
      box.map((interval, i) =>
        i === axis
          ? reverse
            ? iv(interval.lo, extent)
            : iv(0, interval.hi)
          : { ...interval }
      )
    ),
    exact: outRegion.exact,
    reasons: outRegion.reasons,
  });
  return count(prefix);
}

/**
 * A scan is neither pointwise nor a clean reduction: the dependency is
 * triangular, so tiles along the scan axis are ordered rather than independent.
 */
function cumsumDependencyNote(ctx: NoteCtx): DependencyNoteDraft | null {
  if (!ctx.inRegions[0]) return null;
  const axis = ctx.attrs.axis as number;
  const reverse = Boolean(ctx.attrs.reverse);
  const extent = ctx.inShapes[0][axis];
  return {
    key: `scan:${axis}:${reverse}`,
    subject: ctx.outNames[0],
    severity: 1,
    flags: [
      {
        tensorId: ctx.inIds[0],
        text: `triangular cone - prefix over axis ${axisWord(ctx.inAxisNames[0], ctx.inDims[0], axis)}`,
      },
    ],
    summary:
      `${ctx.outNames[0]} is a prefix scan of ${ctx.inNames[0]} along axis ` +
      `${axisWord(ctx.inAxisNames[0], ctx.inDims[0], axis)}: tiles run in order`,
    text:
      `cumulative_sum is a prefix scan along axis ${axisWord(ctx.inAxisNames[0], ctx.inDims[0], axis)} ` +
      `(${extent} wide), so element i of ${ctx.outNames[0]} depends on ` +
      `${reverse ? "every later" : "every earlier"} element of ${ctx.inNames[0]} - the cone is ` +
      `triangular, not rectangular. Tiles along axis ${axisWord(ctx.inAxisNames[0], ctx.inDims[0], axis)} must ` +
      `run in order and carry the running value across the boundary.`,
  };
}

/** Triangular dependency cone: output o depends on inputs [0, o] (or [o, n) reversed). */
export const cumsumOp: OpSpec = {
  name: "cumulative_sum",
  attrs: { axis: axis(), reverse: bool({ default: false }) },
  arity: { inputs: 1, outputs: 1 },
  inferAxisNames: sameAxisNames,
  inferSymShapes: sameSymShape,
  dependencyNote: cumsumDependencyNote,
  inferDTypes: uniformDTypeOutputs("cumulative_sum"),
  inferShapes: (inShapes) => [inShapes[0].slice()],
  backward: (_s, outBox, ctx) => {
    const { axis, reverse } = cfg(ctx);
    const n = ctx.inShapes[0][axis];
    const b: Box = outBox.map((I, ax) =>
      ax === axis ? (reverse ? iv(I.lo, n) : iv(0, I.hi)) : { ...I }
    );
    return [fromBox(b)];
  },
  forward: (_s, inBox, ctx) => {
    const { axis, reverse } = cfg(ctx);
    const n = ctx.outShapes[0][axis];
    const b: Box = inBox.map((I, ax) =>
      ax === axis ? (reverse ? iv(0, I.hi) : iv(I.lo, n)) : { ...I }
    );
    return [fromBox(b)];
  },
  multiplicity: (_s, outBox, _inSlot, ctx) => {
    const { axis, reverse } = cfg(ctx);
    const budget = limitsOf(ctx).tallyPieces;
    const scanned = prefixSteps(outBox[axis], ctx.inShapes[0][axis], budget, reverse);
    const perAxis = outBox.map((I, ax) => (ax === axis ? scanned.steps : [{ lo: I.lo, hi: I.hi, count: 1 }]));
    return separableTally(perAxis, budget, scanned.exact, scanned.exact ? [] : ["multiplicity cap"]);
  },
  flopsForRegion: (_s, outRegion, ctx) => scanFlops(outRegion, ctx),
};
