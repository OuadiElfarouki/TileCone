import { RANK_GAP, type Rect } from "./graph-geometry";
import { frameBounds, type PlacedFrame } from "./frames";
import { nodeKey, type LayoutDirection, type PlacedGraphNode } from "./graph-scene";
import type { NodeOffsets } from "./node-layout";

/*
 * Closing the room that folding in place, or moving nodes away, leaves free
 * (canvas_grouping.md, "Folding and unfolding in place"). Reset would close it
 * too, but by arranging the graph again and dropping what the reader arranged.
 */

/**
 * How far back each node moves along the layout direction, by scene key, to
 * leave no empty band wider than the layout's own gap between ranks. Empty when
 * there is none.
 *
 * A band is empty when no node and no frame reaches into it, so everything on
 * its far side moves back together: order, alignment and overlapping rows are
 * kept, and nothing comes closer than that gap. Bands across the layout
 * direction are left alone, since a long connector may run through one.
 */
export function closedBands(
  nodes: readonly PlacedGraphNode[], frames: readonly PlacedFrame[], direction: LayoutDirection
): Map<string, number> {
  const [at, size] = direction === "LR" ? ["x", "w"] as const : ["y", "h"] as const;
  const spans: { rect: Rect; key: string | null }[] = [
    ...nodes.map((node) => ({ rect: node, key: nodeKey(node.kind, node.id) })),
    ...frames.map((frame) => ({ rect: frameBounds(frame.rect), key: null })),
  ].sort((a, b) => a.rect[at] - b.rect[at]);
  const back = new Map<string, number>();
  let end = spans[0]?.rect[at] ?? 0, closed = 0;
  for (const { rect, key } of spans) {
    // A fraction of a pixel is rounding in the layout, not a band.
    const spare = rect[at] - end - RANK_GAP[direction];
    if (spare > 0.5) closed += spare;
    end = Math.max(end, rect[at] + rect[size]);
    if (closed && key !== null) back.set(key, closed);
  }
  return back;
}

/**
 * The offsets from the generated positions `base` that draw `nodes`, the scene as
 * placed, with its empty bands closed. Null when there is nothing to close.
 */
export function tidiedOffsets(
  base: readonly PlacedGraphNode[], nodes: readonly PlacedGraphNode[], frames: readonly PlacedFrame[],
  direction: LayoutDirection
): NodeOffsets | null {
  const back = closedBands(nodes, frames, direction);
  if (!back.size) return null;
  const drawn = new Map(nodes.map((node) => [nodeKey(node.kind, node.id), node]));
  const offsets: NodeOffsets = Object.create(null);
  for (const node of base) {
    const key = nodeKey(node.kind, node.id), placed = drawn.get(key);
    if (!placed) continue;
    const by = back.get(key) ?? 0;
    const dx = placed.x - node.x - (direction === "LR" ? by : 0);
    const dy = placed.y - node.y - (direction === "TB" ? by : 0);
    if (Math.abs(dx) >= 1e-6 || Math.abs(dy) >= 1e-6) offsets[key] = { dx, dy };
  }
  return offsets;
}
