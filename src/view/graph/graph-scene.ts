import type { DrawingScale } from "../tensor/drawing-scale";
import {
  cubicPath,
  curvedEdge,
  fanSpacing,
  fannedFlowMark,
  pointOnCubic,
  type Rect,
  WORLD_MARGIN,
} from "./graph-geometry";
import { frameBounds, keepFramesClean, placeFrames, type PlacedFrame } from "./frames";
import type { NodeOffsets } from "./node-layout";
import type { CollapsedGroup } from "./collapse";

export type GraphNodeKind = "tensor" | "op";

export type PlacedGraphNode = Rect & {
  id: string;
  kind: GraphNodeKind;
  /** Where connectors attach, relative to the node: a tensor card's grid. The
   * whole node when absent. */
  port?: Rect;
  /** The operations a folded node stands for, in order; the node has the id of the last.
   * A collapsed group's node stands for all its members. */
  calls?: string[];
  /** The key of the collapsed group this node is drawn for. */
  group?: string;
  /** The tensors a collapsed group's node hides, in graph order: what it has to
   * account for, recorded by the layout so nothing downstream recomputes it. */
  hidden?: string[];
};

export type GraphLink = {
  from: string;
  to: string;
  tensorId: string;
  opId: string;
  /** Zero-based destination input slot. Present only on incoming links of
   * operations with more than one operand. */
  /** The operand's position in the call as written, numbers included. */
  operandSlot?: number;
};

export type RoutedGraphEdge = GraphLink & {
  key: string;
  path: string;
  mark: string;
  operandLabel?: { text: string; x: number; y: number };
};

/** Which way values travel: left to right, or top to bottom. */
export type LayoutDirection = "LR" | "TB";

/** What a graph is laid out as: its direction, and the tensors whose cards are folded away. */
export type Arrangement = { direction: LayoutDirection; folded: readonly string[] };

/** What the canvas asks the layout for: the arrangement, with the folds that stay
 * within groups, and the groups the reader collapsed. It is derived when drawing and
 * never stored, since the groups and their disclosure are kept with the groups. */
export type DrawnArrangement = Arrangement & {
  collapsed: readonly CollapsedGroup[];
  /** Unfolded groups, drawn inside a frame: the layout places each one's members together. */
  framed?: readonly FramedGroup[];
  /** What to draw cards at (`arrangedScale`). It follows from the folds and groups here
   * when absent, and is given where `folded` leaves out a tensor shown on demand. */
  scale?: DrawingScale;
};

/** An unfolded group, by key and members, as the layout clusters it. */
export type FramedGroup = { key: string; nodeIds: readonly string[] };

/** What an unfolded group's frame holds, as scene keys: its drawn operations and
 * the tensors folding it would hide. Tensors it reads or that are read outside stay out. */
export type GroupFrame = { key: string; nodes: readonly string[] };

export const sameFolds = (a: readonly string[], b: readonly string[]): boolean =>
  a.length === b.length && a.every((id, i) => id === b[i]);

/* The name is left out: renaming a collapsed group changes its node's width, not
   which nodes are drawn, so it is carried like any change of size rather than
   letting a fresh placement move unrelated cards. */
const sameCollapsed = (a: readonly CollapsedGroup[], b: readonly CollapsedGroup[]): boolean =>
  a.length === b.length && a.every((group, i) => group.key === b[i].key && sameFolds(group.nodeIds, b[i].nodeIds));

const sameFramed = (a: readonly FramedGroup[] = [], b: readonly FramedGroup[] = []): boolean =>
  a.length === b.length && a.every((group, i) => group.key === b[i].key && sameFolds(group.nodeIds, b[i].nodeIds));

/** Whether two layouts draw the same nodes: the same folds, collapsed groups and frames. */
export const sameDrawing = (a: DrawnArrangement, b: DrawnArrangement): boolean =>
  sameFolds(a.folded, b.folded) && sameCollapsed(a.collapsed, b.collapsed) && sameFramed(a.framed, b.framed);

export type BaseGraphLayout = DrawnArrangement & {
  /** The scale this placement was made for. Cards are drawn at it, and not at that of
   * the arrangement asked for, so that a card and its place change together. */
  scale: DrawingScale;
  nodes: PlacedGraphNode[];
  /** One per framed group, in `framed` order. */
  frames?: GroupFrame[];
  links: GraphLink[];
  width: number;
  height: number;
};

export type GraphScene = {
  nodes: PlacedGraphNode[];
  edges: RoutedGraphEdge[];
  /** Frames around unfolded groups, measured from the drawn nodes. */
  frames: PlacedFrame[];
  /** World-space origin of the bounds of what is drawn. Either value may be negative;
   * node coordinates themselves stay unnormalised so a live drag never shifts its peers. */
  left: number;
  top: number;
  width: number;
  height: number;
};

/** The rect a node's connectors attach to, in world space. */
export function anchorRect(node: PlacedGraphNode): Rect {
  const { port } = node;
  return port ? { x: node.x + port.x, y: node.y + port.y, w: port.w, h: port.h } : node;
}

/** The scene's key for a node of either kind: `t:<tensor>` / `n:<node>`. */
export const nodeKey = (kind: GraphNodeKind, id: string): string =>
  `${kind === "tensor" ? "t" : "n"}:${id}`;

/** The kind and id a scene key names, or null when it is not one. */
export function readNodeKey(key: string): { kind: GraphNodeKind; id: string } | null {
  if (key.startsWith("t:")) return { kind: "tensor", id: key.slice(2) };
  if (key.startsWith("n:")) return { kind: "op", id: key.slice(2) };
  return null;
}

const graphId = (node: PlacedGraphNode): string => nodeKey(node.kind, node.id);

/**
 * Apply user movement and route the live connectors without invoking Dagre.
 * This is intentionally cheap enough to run for every drag frame.
 */
export function buildGraphScene(
  base: BaseGraphLayout,
  nodeOffsets: Readonly<NodeOffsets>,
  nodeSizes: Readonly<Record<string, Pick<Rect, "w" | "h"> & { port?: Rect }>> = {}
): GraphScene {
  const sized = base.nodes.map((node) => {
    const size = nodeSizes[graphId(node)];
    return size ? { ...node, ...size } : node;
  });
  const moved = sized.map((node) => {
    const offset = nodeOffsets[graphId(node)];
    return offset ? { ...node, x: node.x + offset.dx, y: node.y + offset.dy } : node;
  });
  // No node is drawn inside a frame it does not belong to (`keepFramesClean`).
  const nodes = base.frames?.length ? keepFramesClean(moved, sized, base.frames) : moved;
  const frames = base.frames?.length ? placeFrames(nodes, base.frames) : [];
  const nodesByGraphId = new Map(nodes.map((node) => [graphId(node), node]));

  // Parallel connectors fan around their shared centre line in operand order.
  const pairCounts = new Map<string, number>();
  for (const link of base.links) {
    const key = `${link.from}|${link.to}`;
    pairCounts.set(key, (pairCounts.get(key) ?? 0) + 1);
  }
  const pairSlots = new Map<string, number>();
  const edges: RoutedGraphEdge[] = [];
  for (const link of base.links) {
    const pairKey = `${link.from}|${link.to}`;
    const slot = pairSlots.get(pairKey) ?? 0;
    pairSlots.set(pairKey, slot + 1);
    const from = nodesByGraphId.get(link.from);
    const to = nodesByGraphId.get(link.to);
    if (!from || !to) continue;
    const count = pairCounts.get(pairKey)!;
    // Connectors end on a card's grid: its box is as wide as the header label
    // and as tall as the header rows, so ending there left a vector's or a
    // short tensor's connector stopping short of the grid it belongs to.
    const a = anchorRect(from);
    const b = anchorRect(to);
    const down = base.direction === "TB";
    const spacing = fanSpacing(a, b, count, down);
    const curve = curvedEdge(a, b, (slot - (count - 1) / 2) * spacing, down);
    edges.push({
      ...link,
      key: `${pairKey}#${slot}`,
      path: cubicPath(curve),
      mark: fannedFlowMark(curve, slot, count, spacing),
      ...(link.operandSlot !== undefined
        ? {
            operandLabel: {
              text: `arg${link.operandSlot}`,
              ...pointOnCubic(curve, 0.72),
            },
          }
        : {}),
    });
  }

  // Frames reach past their nodes by the padding and the label tab. The bounds are those
  // of what is drawn: an edit in place can leave part of the layout's own area empty.
  const extents = [...nodes, ...frames.map((frame) => frameBounds(frame.rect))];
  const [left, top, right, bottom] = extents.length ? [
    Math.min(...extents.map((node) => node.x)) - WORLD_MARGIN,
    Math.min(...extents.map((node) => node.y)) - WORLD_MARGIN,
    Math.max(...extents.map((node) => node.x + node.w)) + WORLD_MARGIN,
    Math.max(...extents.map((node) => node.y + node.h)) + WORLD_MARGIN,
  ] : [0, 0, base.width, base.height];

  return {
    nodes,
    edges,
    frames,
    left,
    top,
    width: right - left,
    height: bottom - top,
  };
}
