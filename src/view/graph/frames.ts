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
 * shortest distance any of them could go, so it moves rigidly. Each axis is then
 * cut at the first point along the way where a frame would hold a node it does not
 * own or two frames would meet, because a frame grows with a member dragged out of
 * it; a clear far side does not let a long step jump a frame. The axes are taken one
 * after the other, x first, so a diagonal move that meets a frame slides along it
 * as it does along a node.
 */
export function constrainSetMotion(
  nodes: readonly PlacedGraphNode[], moving: ReadonlySet<string>, delta: { x: number; y: number },
  frames: readonly GroupFrame[] = []
): { x: number; y: number } {
  const movers = nodes.filter((node) => moving.has(keyOf(node)));
  if (!movers.length) return { x: 0, y: 0 };
  const at = (dx: number, dy: number) => nodes.map((node) =>
    moving.has(keyOf(node)) ? { ...node, x: node.x + dx, y: node.y + dy } : node);
  // A scene already in conflict is not made the mover's fault.
  const framed = frames.length > 0 && !frameConflicts(nodes, frames).length;
  /* Two boxes overlap over a stretch of travel at least as long as the smaller
     one is thick, so checking at half that spacing cannot step over a frame or a
     node, whatever distance one pointer event asks for. */
  const spacing = Math.max(1, Math.min(...nodes.map((node) => Math.min(node.w, node.h))) / 2);
  /** The longest part of `went` along one axis that keeps the frames clean, checked along the way. */
  const clean = (went: number, place: (t: number) => PlacedGraphNode[]): number => {
    if (!framed || went === 0) return went;
    const checks = Math.ceil(Math.abs(went) / spacing);
    let ok = 0;
    for (let check = 1; check <= checks; check++) {
      const t = check / checks;
      if (!frameConflicts(place(t), frames).length) {
        ok = t;
        continue;
      }
      let bad = t;
      for (let step = 0; step < 12; step++) {
        const mid = (ok + bad) / 2;
        if (frameConflicts(place(mid), frames).length) bad = mid; else ok = mid;
      }
      break;
    }
    return went * ok;
  };
  /** How far the set may go along one axis from `start`, against the nodes that stay. */
  const sweep = (start: readonly PlacedGraphNode[], requested: number, pick: "x" | "y"): number => {
    if (requested === 0) return 0;
    const blockers = start.filter((node) => !moving.has(keyOf(node)));
    const request = pick === "x" ? { x: requested, y: 0 } : { x: 0, y: requested };
    return start.filter((node) => moving.has(keyOf(node))).reduce((shortest, node) => {
      const went = constrainRectMotion(node, request, blockers)[pick] - node[pick];
      return Math.abs(went) < Math.abs(shortest) ? went : shortest;
    }, requested);
  };
  const sweptX = sweep(nodes, delta.x, "x");
  const x = clean(sweptX, (t) => at(sweptX * t, 0));
  const sweptY = sweep(at(x, 0), delta.y, "y");
  const y = clean(sweptY, (t) => at(x, sweptY * t));
  return { x, y };
}

/** The operation nodes a rectangle touches, as scene nodes. */
export function operationsInRect(nodes: readonly PlacedGraphNode[], rect: Rect): PlacedGraphNode[] {
  return nodes.filter((node) => node.kind === "op" && overlaps(rect, node));
}
