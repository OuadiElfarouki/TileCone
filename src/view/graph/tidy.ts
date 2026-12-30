import { RANK_GAP, type Rect } from "./graph-geometry";
import { frameBounds, type PlacedFrame } from "./frames";
import { nodeKey, type LayoutDirection, type PlacedGraphNode } from "./graph-scene";
import { subtractOffsets, takenBack, type NodeOffsets } from "./node-layout";

/*
 * Closing the room that folding in place, or moving nodes away, leaves free
 * (canvas_grouping.md, "Folding and unfolding in place"). Reset would close it
 * too, but by arranging the graph again and dropping what the reader arranged.
 */

/**
 * How much wider than `RANK_GAP` the gaps of a generated layout get. Beside a
 * frame the layout leaves up to half a gap more, for the border ranks it gives
 * a cluster; that is its spacing and not room left over.
 */
const GENERATED_SPREAD = 1.5;

/**
 * How far back each node moves along the layout direction, by scene key, to
 * bring every empty band wider than the layout leaves down to its gap between
 * ranks. Empty when there is none, as on any generated layout.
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
    const band = rect[at] - end, gap = RANK_GAP[direction];
    // A fraction of a pixel is rounding in the layout.
    if (band > gap * GENERATED_SPREAD + 0.5) closed += band - gap;
    end = Math.max(end, rect[at] + rect[size]);
    if (closed && key !== null) back.set(key, closed);
  }
  return back;
}

/**
 * The places between the two sides of a band that bring back a node beside it: one
 * moved back from the band's near side, or on from its far side. Only the nodes at
 * a band's edges count, since a move elsewhere did not open it, and taking that
 * move back would lose what the reader arranged. `move` is a node's own move along
 * the layout, by scene key.
 */
function placesBetween(
  nodes: readonly PlacedGraphNode[], back: ReadonlyMap<string, number>, direction: LayoutDirection, move: (key: string) => number
): number[] {
  const [at, size] = direction === "LR" ? ["x", "w"] as const : ["y", "h"] as const;
  // Nodes between the same two bands move back by the same amount.
  const sides = new Map<number, { first: PlacedGraphNode; last: PlacedGraphNode }>();
  for (const node of nodes) {
    const by = back.get(nodeKey(node.kind, node.id)) ?? 0, side = sides.get(by);
    if (!side) sides.set(by, { first: node, last: node });
    else {
      if (node[at] < side.first[at]) side.first = node;
      if (node[at] + node[size] > side.last[at] + side.last[size]) side.last = node;
    }
  }
  const farthest = Math.max(...sides.keys());
  return [...sides].flatMap(([by, { first, last }]) => {
    const on = move(nodeKey(first.kind, first.id)), off = move(nodeKey(last.kind, last.id));
    return [...(on > 0 ? [by - on] : []), ...(off < 0 ? [by - off] : [])];
  }).filter((place) => place > 0 && place < farthest);
}

/**
 * The offsets from the generated positions `base` that draw `nodes`, the scene as
 * placed, with its empty bands closed. Null when there is nothing to close.
 *
 * Closing a band says only how the two sides come together, not which one moves.
 * The view is fitted again afterwards, so the choice is not seen, but it decides
 * what is left of the reader's own moves (`keptMoves`): a node they moved out to
 * the left has to come back to the right, or its move would outlive the gap it
 * made and open it again on the next layout. What stays is therefore whatever
 * takes back most of what they moved: either side of a band, or, where the two
 * sides were moved apart, a place between them.
 *
 * `offsets` and `placement` are the store's, as drawn. A node of theirs that is
 * not in `base`, being folded away, keeps its offset.
 */
export function tidiedOffsets(
  base: readonly PlacedGraphNode[], nodes: readonly PlacedGraphNode[], frames: readonly PlacedFrame[],
  direction: LayoutDirection, offsets: Readonly<NodeOffsets> = {}, placement: Readonly<NodeOffsets> = {}
): NodeOffsets | null {
  const back = closedBands(nodes, frames, direction);
  if (!back.size) return null;
  const along = direction === "LR" ? "dx" : "dy";
  const drawn = new Map(nodes.map((node) => [nodeKey(node.kind, node.id), node]));
  const moves = Object.entries(subtractOffsets(offsets, placement)).filter(([key, move]) => drawn.has(key) && move[along]);
  const movesLeft = (stays: number) => moves.reduce((sum, [key, move]) =>
    sum + Math.abs(takenBack(move[along], stays - (back.get(key) ?? 0))), 0);
  let stays = 0, left = movesLeft(0);
  const moved = new Map(moves.map(([key, move]) => [key, move[along]]));
  for (const candidate of new Set([...back.values(), ...placesBetween(nodes, back, direction, (key) => moved.get(key) ?? 0)])) {
    const sum = movesLeft(candidate);
    if (sum < left - 1e-6) { stays = candidate; left = sum; }
  }
  const tidied: NodeOffsets = Object.create(null);
  const inBase = new Set(base.map((node) => nodeKey(node.kind, node.id)));
  for (const [key, offset] of Object.entries(offsets)) if (!inBase.has(key)) tidied[key] = offset;
  for (const node of base) {
    const key = nodeKey(node.kind, node.id), placed = drawn.get(key);
    if (!placed) continue;
    const by = stays - (back.get(key) ?? 0);
    const dx = placed.x - node.x + (direction === "LR" ? by : 0);
    const dy = placed.y - node.y + (direction === "TB" ? by : 0);
    if (Math.abs(dx) >= 1e-6 || Math.abs(dy) >= 1e-6) tidied[key] = { dx, dy };
  }
  return tidied;
}
