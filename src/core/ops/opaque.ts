import { dtypeList, optional, shapeList, text } from "./kinds";
import { fromBox, Region } from "../region";
import { resolveShape, Shape } from "../shapes";
import { promoteDTypes, DType } from "../dtypes";
import { OpSpec, Attrs } from "./types";

/**
 * An operation whose shapes are known and whose semantics are not (SYSTEM.md
 * §Barriers). Every output element is assumed to read every input element and
 * every input element to reach every output: a superset by construction, marked
 * inexact with the original name as its reason, so a graph with an unknown
 * operation keeps its downstream cone instead of losing it to pruning.
 *
 * Its arithmetic is unknown: `flopsPerElement` is zero and `unknownWork` makes
 * any FLOP total spanning it `unknown`.
 */

type OpaqueAttrs = {
  /** The operation this stands in for, in its source vocabulary. */
  op: string;
  /** One shape per output: the shapes are known even when nothing else is. */
  shapes: Shape[];
  /**
   * One dtype per output, parallel to `shapes` (the DSL has no record literal),
   * since real operations mix output types (`TopK`: f32 values, i64 indices).
   * A hole takes the promotion of the inputs, a convenience for a hand-authored
   * barrier whose result type is known to be ordinary.
   */
  dtypes?: (DType | null)[];
};

const attrs = {
  op: text({ nonEmpty: true }),
  shapes: shapeList(),
  dtypes: optional(dtypeList()),
};

const attrsOf = (attrs: Attrs) => attrs as unknown as OpaqueAttrs;

/** Every element of a tensor, as the one region that cannot understate. */
const whole = (shape: number[], reason: string): Region => ({
  ...fromBox(shape.map((extent) => ({ lo: 0, hi: extent }))),
  exact: false,
  reasons: [reason],
});

const opName = (attrs: Attrs): string => attrsOf(attrs).op;

const reasonFor = (attrs: Attrs) => `opaque op "${opName(attrs)}"`;

export const opaqueOp: OpSpec = {
  name: "opaque",
  attrs,
  /* Zero inputs is allowed so a constant-like node has a representation
     rather than being dropped, though a declared tensor is usually better. */
  arity: { inputs: { min: 0 }, outputs: { min: 1 } },
  displayName: opName,

  validateArity(_inputCount, outputCount, attrs) {
    const { shapes, dtypes } = attrsOf(attrs);
    if (shapes.length !== outputCount)
      throw new Error(`declares ${shapes.length} output shape(s) for ${outputCount} output(s)`);
    if (dtypes && dtypes.length !== outputCount)
      throw new Error(`declares ${dtypes.length} output dtype(s) for ${outputCount} output(s)`);
  },

  inferShapes: (_inShapes, attrs, params) =>
    attrsOf(attrs).shapes.map((shape) => resolveShape(shape, params ?? {})),

  /* Neither axis names nor symbolic extents cross a barrier: an operation that
     cannot say what it computes cannot claim an output axis is the same axis as
     an input one. Both hooks are therefore deliberately absent. */

  inferDTypes: (inDTypes, attrs, outShapes) => {
    const declared = attrsOf(attrs).dtypes;
    return outShapes.map((_shape, slot) => {
      const stated = declared?.[slot];
      if (stated) return stated;
      // Nothing to promote and nothing declared: the barrier would have to
      // invent a type for a tensor whose bytes every footprint below it counts.
      if (!inDTypes.length)
        throw new Error(
          `output ${slot} has no declared dtype and no inputs to promote from`
        );
      return promoteDTypes(inDTypes);
    });
  },

  backward: (_outSlot, _outBox, ctx) =>
    ctx.inShapes.map((shape) => whole(shape, reasonFor(ctx.attrs))),

  forward: (_inSlot, _inBox, ctx) =>
    ctx.outShapes.map((shape) => whole(shape, reasonFor(ctx.attrs))),

  unknownWork: true,
  flopsPerElement: () => 0,

  dependencyNote: (ctx) => {
    const op = opName(ctx.attrs);
    // A barrier that reads nothing bounds nothing: there are no inputs to widen
    // to, so the claim is not an over-approximation and saying "read in full"
    // would describe operands it does not have. What a reader needs to know is
    // the other half - that its arithmetic is still uncounted.
    if (!ctx.inIds.length)
      return {
        summary: `${op} is an unmodelled barrier; its arithmetic is not counted`,
        text:
          ` ${op} is carried as a barrier and reads no tensor in this graph, so nothing upstream` +
          ` constrains it. Its own arithmetic is not counted.`,
        key: `opaque-source:${op}`,
        subject: ctx.outIds[0],
        severity: 1,
      };
    return {
      summary: `${op} is unmodelled: its inputs are read in full`,
      text:
        ` ${op} is carried as a barrier: its semantics are not modelled, so one output element` +
        ` is assumed to read every input element in full. Everything through it is a bound, and` +
        ` its own arithmetic is not counted.`,
      key: `opaque:${op}`,
      subject: ctx.outIds[0] ?? ctx.inIds[0],
      severity: 3,
      flags: ctx.inIds.map((tensorId) => ({ tensorId, text: `read in full by ${op}` })),
    };
  },
};
