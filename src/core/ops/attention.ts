import { bool } from "./kinds";
import { Interval, Region, empty, fromBox, iv, weightedCount } from "../region";
import { Sym } from "../shapes";
import { DependencyNoteDraft, NoteCtx, OpCtx, OpSpec, SymEquality, floatingDTypeOutputs } from "./types";
import { prefixSteps, separableTally, type Step } from "../tally";
import { axisWord, firstNamedAxis } from "./axis-names";
import { limitsOf } from "./limits";

/* Inputs: query [..., L, D], key [..., S, D], value [..., S, N]. Output [..., L, N].
   Row i of the output is softmax(query[i] @ key.T * scale) @ value over the keys 0 to i. */

const ROLES = ["query", "key", "value"] as const;

/** The axis of rows, tokens in most models: the last but one of every operand. */
const rowAxis = (ctx: OpCtx) => ctx.outShapes[0].length - 2;
const extentAt = (ctx: OpCtx, slot: number, axis: number) => ctx.inShapes[slot][axis];

/** The extents that must agree: batch axes of all three, the width of query and key, the rows of key and value. */
function equalities(rank: number): { slots: [number, number]; axis: number }[] {
  const batch = Array.from({ length: rank - 2 }, (_, axis) => axis);
  return [
    ...batch.flatMap((axis) => [{ slots: [0, 1] as [number, number], axis }, { slots: [0, 2] as [number, number], axis }]),
    { slots: [0, 1], axis: rank - 1 },
    { slots: [1, 2], axis: rank - 2 },
  ];
}

const wordFor = ({ slots: [a, b], axis }: { slots: [number, number]; axis: number }) =>
  `${ROLES[a]} axis ${axis} and ${ROLES[b]} axis ${axis}`;

/** Pairs of a row in [lo, hi) and a key it sees, of `keys` in all. */
const pairsIn = ({ lo, hi }: Interval, keys: number): number => {
  // Rows before the last key see one key more than the row above. Of their number and the sum
  // of their first and last count, one is even: halving it keeps the product exact.
  const from = Math.min(lo, keys), to = Math.min(hi, keys);
  const rising = to - from, ends = from + 1 + to;
  return (rising % 2 ? rising * (ends / 2) : (rising / 2) * ends) + (hi - lo - rising) * keys;
};

/**
 * What the unmasked form, `matmul`, `multiply`, `softmax` and `matmul`, costs over the
 * pairs of a row and a key that the mask keeps. The scores and weights of a row are
 * shared by all its output features, so they count once for the features selected.
 */
function attentionFlops(outRegion: Region, ctx: OpCtx): number {
  const rows = rowAxis(ctx), features = rows + 1;
  const keys = extentAt(ctx, 1, rows), width = extentAt(ctx, 0, features);
  const upToRows = Array.from({ length: features }, (_, axis) => axis);
  const pairs = (axes: number[]) =>
    weightedCount(outRegion, axes, (I, axis) => (axis === rows ? pairsIn(I, keys) : I.hi - I.lo));
  // A sum of one term adds nothing.
  const sum = (terms: number) => (terms > 1 ? 2 : 1);
  const perPair = sum(width) * width + 1 + 8;
  return perPair * pairs(upToRows) + sum(keys) * pairs([...upToRows, features]);
}

/** The one operation whose own intermediates a reader knows by name, so the note says that no figure holds them. */
function attentionDependencyNote(ctx: NoteCtx): DependencyNoteDraft | null {
  const region = ctx.inRegions[1];
  if (!region?.boxes.length) return null;
  const axis = rowAxis(ctx), rows = extentAt(ctx, 1, axis);
  const last = Math.max(...region.boxes.map((box) => box[axis].hi));
  const word = axisWord(ctx.inAxisNames[1], ctx.inDims[1], axis);
  const operands = [...new Set([ctx.inNames[1], ctx.inNames[2]])].join(" and ");
  const seen = last < rows ? `0:${last} of ${rows}` : `all ${rows}`;
  return {
    key: `causal:${axis}:${rows}`,
    subject: ctx.outNames[0],
    severity: 2,
    flags: [...new Set([ctx.inIds[1], ctx.inIds[2]])].map((tensorId) => ({
      tensorId,
      text: `axis ${word} up to the tile's last row - later keys are masked`,
    })),
    summary: `${ctx.outNames[0]} needs axis ${word} of ${operands} up to its last row (${seen})`,
    text:
      `causal attention lets a row of ${ctx.outNames[0]} see the rows of ${operands} up to its own, so this tile needs ` +
      `${seen} along axis ${word}. The scores are computed inside the operation, one for each row and key it sees, ` +
      `and no figure counts their bytes: a kernel needs room for them beyond the step's memory.`,
  };
}

/**
 * Causal attention, as one operation. Written as a product, a softmax and a product, the
 * last one could not know that the weights of later keys are zero, and would read every
 * value. Attention without a mask has nothing to hide there and keeps its parts.
 */
export const attentionOp: OpSpec = {
  name: "scaled_dot_product_attention",
  displayName: () => "causal attention",
  holdsInside: "the scores of causal attention",
  dependencyNote: attentionDependencyNote,
  attrs: { is_causal: bool({ default: false }) },
  arity: { inputs: 3, outputs: 1 },
  inferAxisNames: (inNames, ctx) => {
    const features = rowAxis(ctx) + 1;
    return [[...firstNamedAxis(inNames, features - 1), inNames[0][features - 1], inNames[2][features]]];
  },
  inferSymShapes: (inSyms) => [[...inSyms[0].slice(0, -1), inSyms[2][inSyms[2].length - 1]] as Sym[]],
  symEqualities: (inSyms) =>
    equalities(inSyms[0].length).map((pair): SymEquality => ({
      left: inSyms[pair.slots[0]][pair.axis], right: inSyms[pair.slots[1]][pair.axis], what: wordFor(pair), input: pair.slots[1],
    })),
  inferDTypes: floatingDTypeOutputs("scaled_dot_product_attention"),
  inferShapes: (inShapes, attrs) => {
    if (!attrs.is_causal)
      throw new Error("only is_causal=true is supported; write attention without a mask as matmul, softmax and matmul, which shows its scores");
    const rank = inShapes[0].length;
    if (rank < 2 || inShapes.some((shape) => shape.length !== rank))
      throw new Error(`query, key and value must have one rank of at least 2, got ${inShapes.map((shape) => shape.length).join(", ")}`);
    for (const pair of equalities(rank)) {
      const [a, b] = pair.slots.map((slot) => inShapes[slot][pair.axis]);
      if (a !== b) throw new Error(`${wordFor(pair)} must be equal, got ${a} and ${b}`);
    }
    return [[...inShapes[0].slice(0, -1), inShapes[2][rank - 1]]];
  },
  backward: (_s, outBox, ctx) => {
    const rows = rowAxis(ctx), features = rows + 1, batch = () => outBox.slice(0, rows).map((I) => ({ ...I }));
    const seen = () => iv(0, Math.min(outBox[rows].hi, extentAt(ctx, 1, rows)));
    // Without keys every weight is missing and the result is zero, whatever the query.
    const query = extentAt(ctx, 1, rows) ? { ...outBox[rows] } : iv(0, 0);
    return [
      fromBox([...batch(), query, iv(0, extentAt(ctx, 0, features))]),
      fromBox([...batch(), seen(), iv(0, extentAt(ctx, 1, features))]),
      fromBox([...batch(), seen(), { ...outBox[features] }]),
    ];
  },
  forward: (inSlot, inBox, ctx) => {
    const rows = rowAxis(ctx), features = rows + 1, outShape = ctx.outShapes[0];
    const first = inBox[rows].lo;
    // With more keys than rows, no row sees the last keys.
    if (first >= outShape[rows] || !extentAt(ctx, 1, rows)) return [empty(outShape.length)];
    return [fromBox([
      ...inBox.slice(0, rows).map((I) => ({ ...I })),
      inSlot === 0 ? { ...inBox[rows] } : iv(first, outShape[rows]),
      inSlot === 2 ? { ...inBox[features] } : iv(0, outShape[features]),
    ])];
  },
  /* A row of the query is read by the features selected in that row. A key or value is
     read by every selected row at or after it, a key by all of their selected features. */
  multiplicity: (_s, outBox, inSlot, ctx) => {
    const rows = rowAxis(ctx), features = rows + 1, budget = limitsOf(ctx).tallyPieces;
    const once = (I: { lo: number; hi: number }, count = 1): Step[] => [{ lo: I.lo, hi: I.hi, count }];
    const selected = outBox[features].hi - outBox[features].lo;
    const along = inSlot === 0
      ? { steps: extentAt(ctx, 1, rows) ? once(outBox[rows]) : [], exact: true }
      : prefixSteps(outBox[rows], extentAt(ctx, 1, rows), budget);
    const across = inSlot === 2 ? once(outBox[features]) : once(iv(0, extentAt(ctx, inSlot, features)), selected);
    return separableTally(
      [...outBox.slice(0, rows).map((I) => once(I)), along.steps, across], budget, along.exact, along.exact ? [] : ["multiplicity cap"]
    );
  },
  flopsForRegion: (_s, outRegion, ctx) => attentionFlops(outRegion, ctx),
};
