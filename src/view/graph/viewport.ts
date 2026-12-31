/**
 * The canvas viewport as arithmetic: what scale and offset shows a scene, a
 * node or an operation with its cards, and how far a zoom may go.
 * `useGraphViewport` applies it to the DOM.
 */

import { MIN_SIDE_PX } from "../tensor/tiling";
import type { GraphScene, PlacedGraphNode } from "./graph-scene";

/** Canvas height the overlay bars cover. */
export type Insets = { top: number; bottom: number };
const NO_INSETS: Insets = { top: 0, bottom: 0 };

/** The transform that centres a scene in the viewport at the largest scale that shows all of it. */
export function fittedTransform(
  scene: Pick<GraphScene, "left" | "top" | "width" | "height">,
  viewport: { width: number; height: number },
  bounds: { min: number; max: number } = { min: 0, max: 1.25 },
  /** Canvas height the overlay bars cover at the top and bottom. The scene is
   * fitted between them, so no bar sits over a card's title. */
  insets: Insets = NO_INSETS
): { x: number; y: number; k: number } {
  const height = viewport.height - insets.top - insets.bottom;
  const natural = Math.min(
    Math.max(1, viewport.width - 40) / Math.max(1, scene.width),
    Math.max(1, height - 40) / Math.max(1, scene.height),
    1.25
  );
  // Fit is an overview: the manual legibility floor must not crop the scene.
  const k = Math.min(bounds.max, natural);
  /* Centre the scaled scene on both axes rather than pinning it to the top
     left. One axis is what `natural` was limited by and keeps the 20px margin
     exactly; the slack on the other used to collect entirely below and to the
     right of the graph. Margins only grow here, never shrink, so the reason the
     20px exists - keeping overview labels inside the viewport - still holds. */
  return {
    x: (viewport.width - scene.width * k) / 2 - scene.left * k,
    y: insets.top + (height - scene.height * k) / 2 - scene.top * k,
    k,
  };
}

/**
 * The low clamp of a manual zoom. Because `fit` may sit below the legibility floor, the floor for a manual
 * gesture is the lower of the two - and it is derived from the scene, never
 * from the current scale. Keying it to the current `k` let zooming in past the
 * floor raise the floor, so the fitted overview became unreachable by wheel or
 * button.
 */
export function lowZoomBound(
  scene: Pick<GraphScene, "left" | "top" | "width" | "height">,
  viewport: { width: number; height: number },
  bounds: { min: number; max: number },
  insets: Insets = NO_INSETS
): number {
  return Math.min(bounds.min, fittedTransform(scene, viewport, bounds, insets).k);
}

/** Scales within this of each other are the same scale for display purposes.
 * The fitted scale is recomputed from the viewport, so an exact equality would
 * flicker on a sub-pixel resize. */
export const ZOOM_EPSILON = 1e-3;

/** The offset that brings a node to the middle of the viewport at scale `k`. */
export function centredOn(
  node: Pick<PlacedGraphNode, "x" | "y" | "w" | "h">,
  viewport: { width: number; height: number },
  k: number
): { x: number; y: number } {
  return {
    x: viewport.width / 2 - (node.x + node.w / 2) * k,
    y: viewport.height / 2 - (node.y + node.h / 2) * k,
  };
}

/**
 * The offset that keeps the graph still around the middle of the viewport when some
 * nodes are replaced: the node nearest the middle that is in both arrangements stays
 * where it is on screen. Null when they share none.
 */
export function heldOffset(
  before: readonly PlacedGraphNode[],
  after: readonly PlacedGraphNode[],
  tf: { x: number; y: number; k: number },
  viewport: { width: number; height: number }
): { x: number; y: number } | null {
  const centre = (node: PlacedGraphNode) => ({ x: node.x + node.w / 2, y: node.y + node.h / 2 });
  const kept = new Map(after.map((node) => [`${node.kind}:${node.id}`, node]));
  let best: { from: PlacedGraphNode; to: PlacedGraphNode; away: number } | null = null;
  for (const from of before) {
    const to = kept.get(`${from.kind}:${from.id}`);
    if (!to) continue;
    const { x, y } = centre(from);
    const away = Math.hypot(x * tf.k + tf.x - viewport.width / 2, y * tf.k + tf.y - viewport.height / 2);
    if (!best || away < best.away) best = { from, to, away };
  }
  if (!best) return null;
  const from = centre(best.from), to = centre(best.to);
  return { x: tf.x + (from.x - to.x) * tf.k, y: tf.y + (from.y - to.y) * tf.k };
}

/**
 * The rectangle holding an operation and the
 * cards it reads and writes, or null when the scene does not place it.
 * `fittedTransform` then fits this rectangle the way it fits the whole scene.
 */
export function operandFrame(
  scene: Pick<GraphScene, "nodes">,
  node: { id: string; inputs: readonly string[]; outputs: readonly string[] }
): { left: number; top: number; width: number; height: number } | null {
  const tensors = new Set([...node.inputs, ...node.outputs]);
  const placed = scene.nodes.filter((candidate) =>
    candidate.kind === "op" ? candidate.id === node.id : tensors.has(candidate.id)
  );
  if (!placed.some((candidate) => candidate.kind === "op")) return null;
  const left = Math.min(...placed.map((n) => n.x));
  const top = Math.min(...placed.map((n) => n.y));
  const right = Math.max(...placed.map((n) => n.x + n.w));
  const bottom = Math.max(...placed.map((n) => n.y + n.h));
  return { left, top, width: right - left, height: bottom - top };
}

/**
 * The bounds of a group's operations and the drawn cards they read and write. A
 * member may be drawn inside a folded node, and every member inside a collapsed
 * group's node; either node is framed. A tensor the drawing hides adds nothing.
 * Null when no member is placed.
 */
export function membersFrame(
  scene: Pick<GraphScene, "nodes">,
  members: readonly { id: string; inputs: readonly string[]; outputs: readonly string[] }[]
): { left: number; top: number; width: number; height: number } | null {
  const ids = new Set(members.map((member) => member.id));
  const tensors = new Set(members.flatMap((member) => [...member.inputs, ...member.outputs]));
  const placed = scene.nodes.filter((candidate) => candidate.kind === "op"
    ? ids.has(candidate.id) || (candidate.group !== undefined && ids.has(candidate.group)) ||
      !!candidate.calls?.some((call) => ids.has(call))
    : tensors.has(candidate.id));
  if (!placed.some((candidate) => candidate.kind === "op")) return null;
  const left = Math.min(...placed.map((n) => n.x));
  const top = Math.min(...placed.map((n) => n.y));
  const right = Math.max(...placed.map((n) => n.x + n.w));
  const bottom = Math.max(...placed.map((n) => n.y + n.h));
  return { left, top, width: right - left, height: bottom - top };
}

/** Useful zoom is bounded by legibility at the low end and the canvas backing
 * scale at the high end. Operators do not vote: tensor cards are what the user
 * needs to inspect, and their smallest side determines the floor. */
export function graphZoomBounds(
  nodes: Pick<PlacedGraphNode, "kind" | "w" | "h">[]
): { min: number; max: number } {
  const tensorSides = nodes
    .filter((node) => node.kind === "tensor")
    .map((node) => Math.min(node.w, node.h));
  const smallest = tensorSides.length ? Math.min(...tensorSides) : MIN_SIDE_PX;
  return { min: Math.min(1, MIN_SIDE_PX / smallest), max: 4 };
}

/** How far a background press may travel, in screen px, and still be a click
 * rather than a pan: enough to absorb a hand's tremor on press. */
export const CLICK_SLOP_PX = 4;

/** Whether a background press released at `release` was a
 * click, which deselects, rather than a pan, which does not. */
export function isBackgroundClick(
  press: { x0: number; y0: number },
  release: { clientX: number; clientY: number }
): boolean {
  return Math.hypot(release.clientX - press.x0, release.clientY - press.y0) <= CLICK_SLOP_PX;
}

/** Use the same reference canvas for structural layout and the initial output tile.
 * At 1440×900 with both panels open this is the area between the bars. */
export const referenceFit = ({ width, height }: { width: number; height: number }): number =>
  fittedTransform({ left: 0, top: 0, width, height }, { width: 810, height: 781 }).k;

export const READABLE_FIT = 0.75;

/** A graph that fits at this scale or better is drawn whole. */
export const FOLD_BELOW = 0.5;
