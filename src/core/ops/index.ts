import { Attrs, OpSpec } from "./types";
import { einsumOp, matmulOp, linearOp } from "./einsum";
import { elementwiseOp } from "./elementwise";
import { reduceOp } from "./reduce";
import { softmaxOp } from "./softmax";
import { attentionOp } from "./attention";
import { normalizeOp } from "./normalize";
import {
  transposeOp,
  sliceOp,
  padOp,
  concatOp,
  splitOp,
  expandOp,
  identityLike,
  castOp,
} from "./shape-ops";
import { reshapeOp } from "./reshape";
import { convOp, poolOp } from "./conv";
import { cumsumOp } from "./scan";
import { gatherOp } from "./gather";
import { opaqueOp } from "./opaque";

const registry = new Map<string, OpSpec>();

function registerOp(spec: OpSpec): void {
  if (registry.has(spec.name)) throw new Error(`op "${spec.name}" already registered`);
  registry.set(spec.name, spec);
}

export function getOp(name: string): OpSpec | undefined {
  return registry.get(name);
}

/** What to call a node on screen: its own label, its op's display name, or the
 *  registry name. Used by every surface that shows an operation to a reader. */
export function opLabel(node: { op: string; attrs?: Attrs; label?: string }): string {
  return node.label ?? registry.get(node.op)?.displayName?.(node.attrs ?? {}) ?? node.op;
}

/** A number short enough for a card. One that is cut ends in an ellipsis. */
const shortNumber = (n: number): string => {
  const text = Object.is(n, -0) ? "-0" : String(n);
  return text.length <= 8 ? text : `${Number(n.toPrecision(4))}…`;
};

/**
 * `opLabel` with the operands written as numbers in their positions:
 * `subtract(1, ·)`. A number has no card or edge of its own, so without this
 * `1 - X` and `X - 1` would be drawn alike. The tensors are left to the edges.
 */
export function opCallLabel(node: { op: string; attrs?: Attrs; label?: string }): string {
  const numbers = node.attrs?.numbers;
  if (!Array.isArray(numbers)) return opLabel(node);
  return `${opLabel(node)}(${(numbers as (number | null)[]).map((n) => (n === null ? "·" : shortNumber(n))).join(", ")})`;
}

/**
 * Every registered operation, in registration order.
 *
 * Exported so that "the op registry" can be a thing tests and tooling iterate
 * rather than a list maintained by hand in parallel with this file. The oracle
 * corpus and the adjointness law both drive off it, so registering an operation
 * without a fixture fails the suite instead of silently going untested.
 */
export function listOps(): OpSpec[] {
  return [...registry.values()];
}

[
  einsumOp,
  matmulOp,
  linearOp,
  elementwiseOp,
  reduceOp,
  softmaxOp,
  attentionOp,
  normalizeOp,
  transposeOp,
  sliceOp,
  padOp,
  concatOp,
  splitOp,
  expandOp,
  reshapeOp,
  convOp,
  poolOp,
  cumsumOp,
  gatherOp,
  identityLike("identity"),
  castOp,
  identityLike("contiguous"),
  opaqueOp,
].forEach(registerOp);
