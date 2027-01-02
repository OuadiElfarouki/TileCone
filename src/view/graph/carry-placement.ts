import { NODE_GAP, Rect, rectsOverlap } from "./graph-geometry";
import { nodeKey, PlacedGraphNode } from "./graph-scene";
import type { NodeOffsets } from "./node-layout";

/** A place is kept as an offset from the layout's, so reading it back can be off by a rounding
 * error. Nodes a whole gap apart must not read as too close, or they move with nothing changed. */
export const ROUNDING = 1e-6;
const tooClose = (a: Rect, b: Rect): boolean => rectsOverlap(a, b, NODE_GAP - ROUNDING);

/**
 * Offsets that keep every node of a size-only rebuild where it was on screen.
 *
 * `previous` is where each node was drawn before the rebuild, keyed by scene
 * node key; `base` is the new generated layout. Each node keeps its previous
 * centre, so a card that changed size grows or shrinks about the point the
 * reader left it at rather than jumping to wherever the new layout put it.
 *
 * Nodes that did not grow are placed first and exactly: shrinking about the
 * same centre cannot bring two of them closer than they were. A node that grew
 * may then overlap a neighbour, so it alone moves, to the nearest place that is
 * free (`clear`). Nodes absent from `previous` start at their generated position.
 */
export function carriedOffsets(
  previous: ReadonlyMap<string, Rect>,
  base: readonly PlacedGraphNode[]
): NodeOffsets {
  const entries = base.map((node) => {
    const key = nodeKey(node.kind, node.id);
    const before = previous.get(key);
    const rect: Rect = before
      ? {
          x: before.x + (before.w - node.w) / 2,
          y: before.y + (before.h - node.h) / 2,
          w: node.w,
          h: node.h,
        }
      : { x: node.x, y: node.y, w: node.w, h: node.h };
    const grew = !before || node.w > before.w || node.h > before.h;
    return { key, node, rect, grew };
  });

  // Stable nodes first, then grown ones left to right, as the graph reads.
  const order = [
    ...entries.filter((entry) => !entry.grew),
    ...entries.filter((entry) => entry.grew).sort((a, b) => a.rect.x - b.rect.x),
  ];

  const placed: Rect[] = [];
  const offsets: NodeOffsets = {};
  for (const entry of order) {
    const rect = entry.grew ? clear(entry.rect, placed) : entry.rect;
    placed.push(rect);
    const dx = rect.x - entry.node.x;
    const dy = rect.y - entry.node.y;
    if (Math.abs(dx) > 1e-6 || Math.abs(dy) > 1e-6) offsets[entry.key] = { dx, dy };
  }
  return offsets;
}

/**
 * `start`, or the nearest place for it that is a node gap clear of every rect in
 * `placed`. Each of those keeps the corner of `start` out of an open box. The nearest
 * point outside them all has an x that is the corner's own or a side of a box, so it is
 * enough to slide up and down at each of those.
 */
export function clear(start: Rect, placed: readonly Rect[]): Rect {
  if (!placed.some((other) => tooClose(start, other))) return start;
  const taken = placed.map((other) => ({
    left: other.x - NODE_GAP - start.w, right: other.x + other.w + NODE_GAP,
    top: other.y - NODE_GAP - start.h, bottom: other.y + other.h + NODE_GAP,
  }));
  const columns = [start.x, ...taken.flatMap(({ left, right }) => [right, left])]
    .sort((a, b) => Math.abs(a - start.x) - Math.abs(b - start.x));
  const down = taken.map((box) => ({ ...box, from: box.top, to: box.bottom })).sort((a, b) => a.from - b.from);
  const up = taken.map((box) => ({ ...box, from: -box.bottom, to: -box.top })).sort((a, b) => a.from - b.from);
  let best = { x: start.x, y: start.y, far: Infinity };
  for (const x of columns) {
    const dx = Math.abs(x - start.x);
    if (dx >= best.far) break;
    const across = ({ left, right }: { left: number; right: number }) => left < x && x < right;
    for (const y of [firstFree(start.y, down.filter(across)), -firstFree(-start.y, up.filter(across))]) {
      const far = Math.hypot(dx, y - start.y);
      if (far < best.far) best = { x, y, far };
    }
  }
  return { ...start, x: best.x, y: best.y };
}

/** The first place from `start` on that lies inside none of the spans, which come in order of `from`. */
function firstFree(start: number, spans: readonly { from: number; to: number }[]): number {
  let at = start;
  for (const { from, to } of spans) {
    if (from >= at) break;
    at = Math.max(at, to);
  }
  return at;
}

/** Keep the chosen node fixed and move only nodes whose reserved footprints
 * overlap. Reserve both fitted and requested sizes: the display's collision
 * pass uses fitted footprints even for cards currently drawn smaller.
 *
 * The chosen node and every node that overlaps no other footprint are placed
 * first, exactly; they cannot overlap one another. Only the rest are cleared
 * against them, so a node pushed aside never displaces one that was clear. */
export function roomForNode(
  base: readonly PlacedGraphNode[], offsets: Readonly<NodeOffsets>, anchor: string,
  sizes: Readonly<Record<string, { w: number; h: number }>>
): NodeOffsets {
  if (!base.some((node) => nodeKey(node.kind, node.id) === anchor)) return offsets;
  const entries = base.map((node) => {
    const key = nodeKey(node.kind, node.id), offset = offsets[key], size = sizes[key];
    const rect: Rect = { x: node.x + (offset?.dx ?? 0), y: node.y + (offset?.dy ?? 0),
      w: Math.max(node.w, size?.w ?? 0), h: Math.max(node.h, size?.h ?? 0) };
    return { key, node, rect };
  });
  const fixed = new Set(entries.filter((entry) => entry.key === anchor ||
    !entries.some((other) => other !== entry && tooClose(entry.rect, other.rect))));
  const placed: Rect[] = [];
  const result: NodeOffsets = Object.create(null);
  for (const entry of [...fixed, ...entries.filter((entry) => !fixed.has(entry))]) {
    const rect = fixed.has(entry) ? entry.rect : clear(entry.rect, placed);
    placed.push(rect);
    const dx = rect.x - entry.node.x, dy = rect.y - entry.node.y;
    if (Math.abs(dx) >= 1e-6 || Math.abs(dy) >= 1e-6) result[entry.key] = { dx, dy };
  }
  return result;
}
