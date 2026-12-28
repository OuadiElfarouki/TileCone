import type { Rect } from "./graph-geometry";
import { nodeKey, type PlacedGraphNode } from "./graph-scene";
import type { NodeOffsets } from "./node-layout";

/*
 * A group edit placed in place (`disclosure-placement.ts`) is shown moving
 * rather than jumping (canvas_grouping.md, "Folding and unfolding in place").
 * The store holds the final offsets from the start; these functions give the
 * offsets drawn at each step, so the scene, its connectors and its frames are
 * built from them as from any placement.
 */

/** How long a group edit takes to settle on the canvas, in ms. */
export const ARRANGE_MS = 250;

/** What a group edit moves from, recorded when it is placed. */
export type ArrangeMotion = {
  /** Where each node was drawn before the edit, by scene key. */
  from: ReadonlyMap<string, Rect>;
  /** Where the nodes that were not drawn come out of: the folded node they were
   * hidden in. Null when they are drawn at their place from the start. */
  appearFrom: Rect | null;
  /** Folding: the frame as it was drawn, which shrinks onto the group's node `to`. */
  ghost: { from: Rect; to: string } | null;
};

/** Leaves quickly and arrives gently, as the viewport's glide does. */
export const easeOut = (progress: number): number => 1 - (1 - Math.min(1, Math.max(0, progress))) ** 3;

const mix = (a: number, b: number, e: number) => a + (b - a) * e;

/** The rect between `a` and `b` at `e`, every side moving linearly. */
export const mixRect = (a: Rect, b: Rect, e: number): Rect =>
  ({ x: mix(a.x, b.x, e), y: mix(a.y, b.y, e), w: mix(a.w, b.w, e), h: mix(a.h, b.h, e) });

/** Where a node that was not drawn starts: at its own size, centred on `origin`. */
export const appearRect = (origin: Rect, size: Pick<Rect, "w" | "h">): Rect =>
  ({ x: origin.x + origin.w / 2 - size.w / 2, y: origin.y + origin.h / 2 - size.h / 2, w: size.w, h: size.h });

const keyOf = (node: PlacedGraphNode): string => nodeKey(node.kind, node.id);

/** Where `final` draws a node of the layout. */
const placed = (node: PlacedGraphNode, final: Readonly<NodeOffsets>): Rect => {
  const offset = final[keyOf(node)];
  return { x: node.x + (offset?.dx ?? 0), y: node.y + (offset?.dy ?? 0), w: node.w, h: node.h };
};

/** Where a node starts: where it was drawn, else where new nodes come out of, else its place. */
function startOf(node: PlacedGraphNode, at: Rect, motion: ArrangeMotion): { rect: Rect; appears: boolean } {
  const was = motion.from.get(keyOf(node));
  if (was) return { rect: was, appears: false };
  return motion.appearFrom ? { rect: appearRect(motion.appearFrom, node), appears: true } : { rect: at, appears: false };
}

/** Whether anything would be seen to move, so a still edit is not animated. */
export function arrangeMoves(
  nodes: readonly PlacedGraphNode[], final: Readonly<NodeOffsets>, motion: ArrangeMotion
): boolean {
  if (motion.ghost) return true;
  return nodes.some((node) => {
    const at = placed(node, final);
    const { rect, appears } = startOf(node, at, motion);
    return appears || Math.abs(rect.x + rect.w / 2 - at.x - at.w / 2) > 0.5 || Math.abs(rect.y + rect.h / 2 - at.y - at.h / 2) > 0.5;
  });
}

/**
 * The offsets drawn at eased progress `e`, for `nodes` (the layout with the
 * sizes drawn), and the nodes that appear. Each node's centre moves on a line
 * from where it starts to where `final` places it; it keeps its new size, so a
 * node that changed size grows or shrinks about the moving centre.
 */
export function arrangeFrame(
  nodes: readonly PlacedGraphNode[], final: Readonly<NodeOffsets>, motion: ArrangeMotion, e: number
): { offsets: NodeOffsets; appearing: Set<string> } {
  const offsets: NodeOffsets = Object.create(null);
  const appearing = new Set<string>();
  for (const node of nodes) {
    const at = placed(node, final);
    const { rect, appears } = startOf(node, at, motion);
    if (appears) appearing.add(keyOf(node));
    const x = mix(rect.x + rect.w / 2, at.x + at.w / 2, e) - at.w / 2;
    const y = mix(rect.y + rect.h / 2, at.y + at.h / 2, e) - at.h / 2;
    offsets[keyOf(node)] = { dx: x - node.x, dy: y - node.y };
  }
  return { offsets, appearing };
}

/**
 * Folding: the frame's outline at `e`, shrinking onto the group's node at `to`
 * and fading, and the scale at which the node is drawn about its centre, from
 * the frame's size down to its own.
 */
export function foldGhost(from: Rect, to: Rect, e: number): { rect: Rect; opacity: number; scale: { x: number; y: number } } {
  return {
    rect: mixRect(from, to, e),
    opacity: 1 - e,
    scale: { x: mix(from.w / to.w, 1, e), y: mix(from.h / to.h, 1, e) },
  };
}
