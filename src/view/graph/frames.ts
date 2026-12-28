import { constrainRectMotion, type Rect } from "./graph-geometry";
import type { GroupFrame, PlacedGraphNode } from "./graph-scene";

/** Space between a frame and what it holds, in world px. */
export const FRAME_PAD = 10;
/** Height of the label tab, which straddles the frame's top edge. */
export const FRAME_LABEL_H = 18;

/** A frame as drawn: its key, its outline and the scene keys it holds. */
export type PlacedFrame = { key: string; rect: Rect; nodes: readonly string[] };

const keyOf = (node: PlacedGraphNode): string => `${node.kind === "tensor" ? "t" : "n"}:${node.id}`;

const overlaps = (a: Rect, b: Rect): boolean =>
  a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

/**
 * The outline around what a frame holds, as drawn: their bounding box and the
 * padding. The frame follows its nodes when they move, so it is measured from
 * the live positions rather than from the layout's cluster.
 */
export function frameRect(rects: readonly Rect[]): Rect | null {
  if (!rects.length) return null;
  const left = Math.min(...rects.map((r) => r.x)), top = Math.min(...rects.map((r) => r.y));
  const right = Math.max(...rects.map((r) => r.x + r.w)), bottom = Math.max(...rects.map((r) => r.y + r.h));
  return { x: left - FRAME_PAD, y: top - FRAME_PAD, w: right - left + 2 * FRAME_PAD, h: bottom - top + 2 * FRAME_PAD };
}

/** The room a frame takes, its label tab included: what nothing else may enter. */
export const frameBounds = (rect: Rect): Rect =>
  ({ x: rect.x, y: rect.y - FRAME_LABEL_H / 2, w: rect.w, h: rect.h + FRAME_LABEL_H / 2 });

export function placeFrames(nodes: readonly PlacedGraphNode[], frames: readonly GroupFrame[]): PlacedFrame[] {
  const byKey = new Map(nodes.map((node) => [keyOf(node), node]));
  return frames.flatMap((frame) => {
    const rect = frameRect(frame.nodes.flatMap((key) => byKey.get(key) ?? []));
    return rect ? [{ key: frame.key, rect, nodes: frame.nodes }] : [];
  });
}

/**
 * What would make the picture lie: a node drawn inside a frame it does not belong
 * to, or two frames over each other. Returns the scene keys involved, members of
 * the frames concerned included, or an empty list when the frames are clean.
 */
export function frameConflicts(nodes: readonly PlacedGraphNode[], frames: readonly GroupFrame[]): string[] {
  const placed = placeFrames(nodes, frames);
  const involved = new Set<string>();
  for (const frame of placed) {
    const bounds = frameBounds(frame.rect);
    const members = new Set(frame.nodes);
    for (const node of nodes) {
      const key = keyOf(node);
      if (members.has(key) || !overlaps(bounds, node)) continue;
      involved.add(key);
      for (const member of frame.nodes) involved.add(member);
    }
    for (const other of placed) {
      if (other === frame || !overlaps(bounds, frameBounds(other.rect))) continue;
      for (const member of [...frame.nodes, ...other.nodes]) involved.add(member);
    }
  }
  return [...involved];
}

/**
 * Stored offsets are kept across a change of arrangement, so a node moved before
 * a group was made can land inside its frame. Those nodes are drawn where the
 * layout put them instead, since the layout keeps each group's cluster clear;
 * their offsets stay stored. Repeats until clean, at most once per node.
 */
export function keepFramesClean(
  nodes: readonly PlacedGraphNode[], laidOut: readonly PlacedGraphNode[], frames: readonly GroupFrame[]
): PlacedGraphNode[] {
  if (!frames.length) return [...nodes];
  const base = new Map(laidOut.map((node) => [keyOf(node), node]));
  let current = [...nodes];
  for (let pass = 0; pass < current.length; pass++) {
    const conflicts = new Set(frameConflicts(current, frames));
    if (!conflicts.size) break;
    let reset = false;
    current = current.map((node) => {
      const home = base.get(keyOf(node));
      if (!conflicts.has(keyOf(node)) || !home || (home.x === node.x && home.y === node.y)) return node;
      reset = true;
      return { ...node, x: home.x, y: home.y };
    });
    if (!reset) break;
  }
  return current;
}

/**
 * How far a set of nodes may move together by `delta`, in world px. Each axis is
 * swept for every moving node against the nodes that stay, and the set takes the
 * shortest distance any of them could go, so it moves rigidly. The result is then
 * shortened until no frame holds a node it does not own and no two frames meet,
 * because a frame grows with a member dragged out of it.
 */
export function constrainSetMotion(
  nodes: readonly PlacedGraphNode[], moving: ReadonlySet<string>, delta: { x: number; y: number },
  frames: readonly GroupFrame[] = []
): { x: number; y: number } {
  const movers = nodes.filter((node) => moving.has(keyOf(node)));
  const blockers = nodes.filter((node) => !moving.has(keyOf(node)));
  if (!movers.length) return { x: 0, y: 0 };
  const along = (requested: { x: number; y: number }, pick: "x" | "y") => movers.reduce((shortest, node) => {
    const moved = constrainRectMotion(node, requested, blockers);
    const went = moved[pick] - node[pick];
    return Math.abs(went) < Math.abs(shortest) ? went : shortest;
  }, requested[pick]);
  const x = delta.x ? along({ x: delta.x, y: 0 }, "x") : 0;
  const shifted = nodes.map((node) => moving.has(keyOf(node)) ? { ...node, x: node.x + x } : node);
  const y = delta.y ? movers.reduce((shortest, node) => {
    const start = { ...node, x: node.x + x };
    const moved = constrainRectMotion(start, { x: 0, y: delta.y }, shifted.filter((other) => !moving.has(keyOf(other))));
    const went = moved.y - start.y;
    return Math.abs(went) < Math.abs(shortest) ? went : shortest;
  }, delta.y) : 0;
  if (!frames.length || (x === 0 && y === 0)) return { x, y };

  const at = (t: number) => nodes.map((node) =>
    moving.has(keyOf(node)) ? { ...node, x: node.x + x * t, y: node.y + y * t } : node);
  // A scene already in conflict is not made the mover's fault.
  if (frameConflicts(nodes, frames).length) return { x, y };
  if (!frameConflicts(at(1), frames).length) return { x, y };
  let clean = 0, dirty = 1;
  for (let step = 0; step < 12; step++) {
    const mid = (clean + dirty) / 2;
    if (frameConflicts(at(mid), frames).length) dirty = mid; else clean = mid;
  }
  return { x: x * clean, y: y * clean };
}

/** The operation nodes a rectangle touches, as scene nodes. */
export function operationsInRect(nodes: readonly PlacedGraphNode[], rect: Rect): PlacedGraphNode[] {
  return nodes.filter((node) => node.kind === "op" && overlaps(rect, node));
}
