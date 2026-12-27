/**
 * How a tensor's shape reads on a card.
 *
 * The compact card header chooses between semantic labels and numeric extents.
 * A label is intentionally not treated as the extent itself: the details view
 * can show the axis identity (`emb`), symbolic extent (`H*D`), and bound extent
 * (`512`) as three related but distinct facts.
 */

import type { ResolvedTensor, Tensor } from "../../core/graph";

export type AxisMode = "symbolic" | "numeric";

/**
 * The symbolic reading of one axis: the name the source gave it, else its
 * verified symbolic extent, else its numeric one. Propagated names have holes
 * where an operation invented an axis, and an operation may carry no symbol,
 * so a symbolic shape may be partly numeric. That is honest: those axes have
 * no symbol to show.
 */
export function axisLabel(tensor: ResolvedTensor, axis: number): string {
  const named = tensor.axisNames?.[axis];
  if (named !== undefined) return named;
  // `symShape` is what resolution established and verified: a declared
  // tensor's own dimensions, or whatever its producing operation could carry
  // across. It is full length, so it also holds the literal where nothing did.
  const symbolic = tensor.symShape[axis];
  return typeof symbolic === "string" ? symbolic : String(tensor.resolved[axis]);
}

/**
 * The name an axis is referred to by in controls and readouts: the source's
 * own name for it, else its position. Unlike `axisLabel`, which reads a shape
 * and so falls back to the declared dimension, this tells one axis from the
 * others, and two axes can share a dimension or an extent but not a position.
 */
export const axisName = (tensor: Pick<Tensor, "axisNames">, axis: number): string =>
  tensor.axisNames?.[axis] ?? `ax${axis}`;

export function shapeLabel(tensor: ResolvedTensor, mode: AxisMode): string {
  const extents = tensor.resolved;
  const parts =
    mode === "numeric"
      ? extents.map(String)
      : extents.map((_, axis) => axisLabel(tensor, axis));
  return `[${parts.join(" × ")}]`;
}

/** The verified symbolic extent expression for every axis, without allowing an
 * axis name to hide it. This is the middle reading between semantic labels and
 * resolved numeric extents in the tensor details. */
export function symbolicExtentLabel(tensor: ResolvedTensor): string {
  const extents = tensor.resolved;
  return `[${extents.map((extent, axis) => {
    const symbolic = tensor.symShape[axis];
    return typeof symbolic === "string" ? symbolic : String(extent);
  }).join(" × ")}]`;
}

/** The longest text a tensor's shape can read as on its card. Room is measured with
 * it, so that switching readings moves nothing. */
export const longestShapeLabel = (tensor: ResolvedTensor): string =>
  [shapeLabel(tensor, "numeric"), shapeLabel(tensor, "symbolic")]
    .reduce((longest, label) => (label.length > longest.length ? label : longest));

/**
 * The readings worth listing in a tensor's details, most semantic first.
 *
 * A reading is dropped when a *less* symbolic one below it says exactly the
 * same thing, which keeps the surviving row named after what it actually is:
 * an unnamed, unparameterised tensor lists one row called `extents`, not three
 * identical rows the first of which claims to be labels.
 */
/** @internal Pure seam exported so the collapse rule is asserted directly. */
export function shapeReadings(tensor: ResolvedTensor): { label: string; value: string }[] {
  const readings = [
    { label: "labels", value: shapeLabel(tensor, "symbolic") },
    { label: "symbols", value: symbolicExtentLabel(tensor) },
    { label: "extents", value: shapeLabel(tensor, "numeric") },
  ];
  return readings.filter(
    (reading, i) => !readings.slice(i + 1).some((later) => later.value === reading.value)
  );
}

/** True when the symbolic reading says nothing the numeric one does not, so a
 * caller can skip offering a toggle that would change nothing. */
export function hasSymbolicShape(tensor: ResolvedTensor): boolean {
  return shapeLabel(tensor, "symbolic") !== shapeLabel(tensor, "numeric");
}

/** What controls and sentences call each axis of one tensor: distinct,
 * preferring what the author wrote, then the symbol the card's shape shows. */
export function distinctAxisNames(tensor: ResolvedTensor): string[] {
  const preferred = tensor.resolved.map((_, axis) => {
    const named = tensor.axisNames?.[axis];
    if (named) return named;
    const symbolic = tensor.symShape[axis];
    return tensor.symProven[axis] && typeof symbolic === "string" ? symbolic : axisName(tensor, axis);
  });
  const names = preferred.map((name, axis) =>
    preferred.filter((other) => other === name).length === 1 ? name : `ax${axis}`
  );
  // An author's name can itself be another axis's positional fallback.
  return new Set(names).size === names.length ? names : names.map((_, axis) => `ax${axis}`);
}
