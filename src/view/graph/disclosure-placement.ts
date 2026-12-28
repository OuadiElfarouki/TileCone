import type { ResolvedGraph } from "../../core/graph";
import type { ArrangeMotion } from "./arrange-tween";
import { groupHiddenTensors, groupNodeId } from "./collapse";
import { NODE_GAP, type Rect } from "./graph-geometry";
import { frameBounds, frameConflicts, frameRect } from "./frames";
import { nodeKey, type GroupFrame, type LayoutDirection, type PlacedGraphNode } from "./graph-scene";
import type { NodeOffsets } from "./node-layout";

/*
 * Folding or unfolding a group changes only the group (canvas_grouping.md,
 * "Folding and unfolding in place"). The layout is computed afresh, since the
 * drawn nodes differ, and these functions turn it into offsets that keep the
 * previous picture: every node stays where it was drawn, and the group takes
 * the place of its frame or of its node.
 */

const keyOf = (node: PlacedGraphNode): string => nodeKey(node.kind, node.id);

const centre = (rect: Rect) => ({ x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 });

/** Offsets that draw each node of `base` at `target`, where it has one. */
function offsetsTo(base: readonly PlacedGraphNode[], target: ReadonlyMap<string, Rect>): NodeOffsets {
  const offsets: NodeOffsets = Object.create(null);
  for (const node of base) {
    const at = target.get(keyOf(node));
    if (!at) continue;
    const dx = at.x - node.x, dy = at.y - node.y;
    if (Math.abs(dx) >= 1e-6 || Math.abs(dy) >= 1e-6) offsets[keyOf(node)] = { dx, dy };
  }
  return offsets;
}

/** A node keeps its drawn place, resized about its centre if its size changed. */
const kept = (node: PlacedGraphNode, drawn: Rect): Rect => ({
  x: drawn.x + (drawn.w - node.w) / 2, y: drawn.y + (drawn.h - node.h) / 2, w: node.w, h: node.h,
});

/**
 * Folding: the group's node is centred where its frame was drawn, and every
 * other node stays where it was drawn. The frame's room is left free.
 */
export function foldedInPlace(
  drawn: ReadonlyMap<string, Rect>, base: readonly PlacedGraphNode[], groupNode: string, frame: Rect
): NodeOffsets {
  const target = new Map<string, Rect>();
  for (const node of base) {
    const key = keyOf(node);
    if (key === groupNode) {
      const c = centre(frame);
      target.set(key, { x: c.x - node.w / 2, y: c.y - node.h / 2, w: node.w, h: node.h });
    } else if (drawn.has(key)) target.set(key, kept(node, drawn.get(key)!));
  }
  return offsetsTo(base, target);
}

/** A set of nodes that moves as one when room is made: a frame and its contents, or a node. */
type Unit = { keys: string[]; rect: Rect };

const meets = (a: Rect, b: Rect, gap: number): boolean =>
  a.x < b.x + b.w + gap && b.x < a.x + a.w + gap && a.y < b.y + b.h + gap && b.y < a.y + a.h + gap;

/**
 * Moves the units that `block` meets away from it along the layout direction,
 * just far enough to clear it by the node gap: those whose centre lies before
 * the block's centre go back, the others forward. A unit that moves pushes on
 * the units it then meets, in the same direction, until everything is clear.
 * Returns how far each unit moved.
 */
export function makeRoom(units: readonly Unit[], block: Rect, direction: LayoutDirection, gap = NODE_GAP): number[] {
  const axis = direction === "LR" ? "x" : "y";
  const size = direction === "LR" ? "w" : "h";
  const moved = units.map(() => 0);
  const rects = units.map((unit) => ({ ...unit.rect }));
  const middle = block[axis] + block[size] / 2;
  // Each side is settled on its own, nearest the block first, so a push travels outward.
  for (const forward of [true, false]) {
    const side = units.map((_, i) => i)
      .filter((i) => (rects[i][axis] + rects[i][size] / 2 >= middle) === forward)
      .sort((a, b) => forward ? rects[a][axis] - rects[b][axis] : rects[b][axis] - rects[a][axis]);
    const pushers: Rect[] = [block];
    for (const i of side) {
      for (const pusher of pushers) {
        if (!meets(rects[i], pusher, gap)) continue;
        const to = forward ? pusher[axis] + pusher[size] + gap : pusher[axis] - gap - rects[i][size];
        const by = to - rects[i][axis];
        if (forward ? by > 0 : by < 0) {
          rects[i][axis] += by;
          moved[i] += by;
        }
      }
      if (moved[i] !== 0) pushers.push(rects[i]);
    }
  }
  return moved;
}

/**
 * Unfolding: the frame opens centred on `anchor`, where the group's node was
 * drawn, its contents arranged as the layout clustered them. Every other node
 * stays where it was drawn, except those the frame meets, which `makeRoom`
 * moves along the layout direction, each other frame with its contents as one.
 * Ungrouping a folded group places its operations the same way, with no frame
 * left around them.
 */
export function unfoldedInPlace(
  drawn: ReadonlyMap<string, Rect>, base: readonly PlacedGraphNode[], opened: GroupFrame, anchor: Rect,
  frames: readonly GroupFrame[], direction: LayoutDirection
): NodeOffsets {
  const byKey = new Map(base.map((node) => [keyOf(node), node]));
  const inside = new Set(opened.nodes);
  const cluster = frameRect(opened.nodes.flatMap((key) => byKey.get(key) ?? []));
  const target = new Map<string, Rect>();
  if (cluster) {
    const from = centre(cluster), to = centre(anchor);
    for (const key of opened.nodes) {
      const node = byKey.get(key);
      if (node) target.set(key, { x: node.x + to.x - from.x, y: node.y + to.y - from.y, w: node.w, h: node.h });
    }
  }
  for (const node of base) {
    const key = keyOf(node);
    if (!inside.has(key)) target.set(key, drawn.has(key) ? kept(node, drawn.get(key)!) : { ...node });
  }
  const openedRect = frameRect(opened.nodes.flatMap((key) => target.get(key) ?? []));
  if (!openedRect) return offsetsTo(base, target);

  // Other frames move whole, so their contents keep their arrangement.
  const owner = new Map<string, number>();
  const units: Unit[] = [];
  for (const frame of frames) {
    if (frame.key === opened.key) continue;
    const rect = frameRect(frame.nodes.flatMap((key) => target.get(key) ?? []));
    if (!rect) continue;
    for (const key of frame.nodes) owner.set(key, units.length);
    units.push({ keys: [...frame.nodes], rect: frameBounds(rect) });
  }
  for (const node of base) {
    const key = keyOf(node);
    if (inside.has(key) || owner.has(key)) continue;
    units.push({ keys: [key], rect: target.get(key)! });
  }
  const moved = makeRoom(units, frameBounds(openedRect), direction);
  const axis = direction === "LR" ? "x" : "y";
  units.forEach((unit, i) => {
    if (!moved[i]) return;
    for (const key of unit.keys) {
      const rect = target.get(key)!;
      target.set(key, { ...rect, [axis]: rect[axis] + moved[i] });
    }
  });
  return offsetsTo(base, target);
}

/**
 * Nodes keep their drawn places, resized about their centres: what a rename or
 * the ungrouping of an unfolded group needs, since both draw the same nodes.
 */
export function keptInPlace(drawn: ReadonlyMap<string, Rect>, base: readonly PlacedGraphNode[]): NodeOffsets {
  const target = new Map<string, Rect>();
  for (const node of base) {
    const at = drawn.get(keyOf(node));
    if (at) target.set(keyOf(node), kept(node, at));
  }
  return offsetsTo(base, target);
}

/**
 * Grouping: the frame is drawn around the members where they are, so nothing
 * moves, when no other node lies inside it. When one does, the members are
 * arranged as the layout clusters them, centred where they were, and the
 * nodes in the way make room, as on unfolding.
 */
export function createdInPlace(
  drawn: ReadonlyMap<string, Rect>, base: readonly PlacedGraphNode[], created: GroupFrame,
  frames: readonly GroupFrame[], direction: LayoutDirection
): NodeOffsets {
  const still = keptInPlace(drawn, base);
  const placed = base.map((node) => {
    const offset = still[keyOf(node)];
    return offset ? { ...node, x: node.x + offset.dx, y: node.y + offset.dy } : node;
  });
  if (!frameConflicts(placed, frames).length) return still;
  const members = frameRect(created.nodes.flatMap((key) => drawn.get(key) ?? []));
  return members ? unfoldedInPlace(drawn, base, created, members, frames, direction) : still;
}

/** A group edit waiting for its layout, as the store records it (`State["groupPlacement"]`). */
export type GroupEdit = { kind: "create" | "fold" | "unfold" | "ungroup"; key: string; nodeIds: readonly string[] };

/**
 * The scene keys of `nodes` that a group of `nodeIds` holds: the operation nodes
 * standing only for members, and the tensors folding the group would hide.
 */
export function groupMemberKeys(
  graph: ResolvedGraph, nodes: readonly PlacedGraphNode[], nodeIds: readonly string[]
): string[] {
  const members = new Set(nodeIds);
  const hidden = new Set(groupHiddenTensors(graph, nodeIds).map((id) => nodeKey("tensor", id)));
  return nodes.filter((node) => node.kind === "op"
    ? node.group === undefined && (node.calls ?? [node.id]).every((call) => members.has(call))
    : hidden.has(keyOf(node))).map(keyOf);
}

/**
 * Places the layout drawn after a group edit in place, from where the nodes and
 * frames were drawn before it, and says what the change moves from for the
 * animation. `layout.nodes` carry the sizes drawn. Null when the previous
 * picture lacks what the edit refers to (the graph changed meanwhile): the new
 * layout's own placement then stands.
 */
export function placeGroupEdit(
  edit: GroupEdit, graph: ResolvedGraph, drawn: ReadonlyMap<string, Rect>, drawnFrames: ReadonlyMap<string, Rect>,
  layout: { nodes: readonly PlacedGraphNode[]; frames?: readonly GroupFrame[]; direction: LayoutDirection }
): { offsets: NodeOffsets; motion: ArrangeMotion } | null {
  const { nodes, direction } = layout;
  const frames = layout.frames ?? [];
  const groupNode = nodeKey("op", groupNodeId(edit.key));
  const frame = frames.find((candidate) => candidate.key === edit.key);
  const drawsGroupNode = nodes.some((node) => keyOf(node) === groupNode);
  const still = (offsets: NodeOffsets) => ({ offsets, motion: { from: drawn, appearFrom: null, ghost: null } });
  const fold = (was: Rect | null | undefined) => was && drawsGroupNode
    ? { offsets: foldedInPlace(drawn, nodes, groupNode, was), motion: { from: drawn, appearFrom: null, ghost: { from: was, to: groupNode } } }
    : null;
  const open = (opened: GroupFrame) => {
    const anchor = drawn.get(groupNode);
    return anchor
      ? { offsets: unfoldedInPlace(drawn, nodes, opened, anchor, frames, direction), motion: { from: drawn, appearFrom: anchor, ghost: null } }
      : null;
  };
  switch (edit.kind) {
    case "fold": return fold(drawnFrames.get(edit.key));
    case "unfold": return frame ? open(frame) : null;
    case "create":
      if (frame) return still(createdInPlace(drawn, nodes, frame, frames, direction));
      // A group made folded takes the place its members were drawn in.
      return fold(frameRect([...drawn].filter(([key]) =>
        edit.nodeIds.some((id) => key === nodeKey("op", id)) ||
        groupHiddenTensors(graph, edit.nodeIds).some((id) => key === nodeKey("tensor", id))).map(([, rect]) => rect)));
    case "ungroup":
      // An unfolded group's members are drawn as they were, without the frame.
      if (drawnFrames.has(edit.key)) return still(keptInPlace(drawn, nodes));
      return drawsGroupNode ? null : open({ key: edit.key, nodes: groupMemberKeys(graph, nodes, edit.nodeIds) });
  }
}
