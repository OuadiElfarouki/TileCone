/** User displacement from a node's generated graph-layout position. */
export type NodeOffset = Readonly<{ dx: number; dy: number }>;

/**
 * Sparse map from a scene node key to its displacement; a node resting at its
 * generated position has no entry.
 *
 * The key is the scene's own node key - `t:<tensor>` for a card, `n:<node>` for
 * an operation - and not a bare id, because both kinds move and the two id
 * spaces are separate: a tensor named `mul` and a `mul` operation are different
 * nodes. DSL identifiers cannot contain `:`, so the prefix is unambiguous.
 */
export type NodeOffsets = Record<string, NodeOffset>;

const REST: NodeOffset = { dx: 0, dy: 0 };
const EPSILON = 1e-6;

/** `a` minus `b`, node by node. */
export function subtractOffsets(a: Readonly<NodeOffsets>, b: Readonly<NodeOffsets>): NodeOffsets {
  const result: NodeOffsets = Object.create(null);
  for (const key of new Set([...Object.keys(a), ...Object.keys(b)])) {
    const from = a[key] ?? REST, by = b[key] ?? REST;
    const dx = from.dx - by.dx, dy = from.dy - by.dy;
    if (Math.abs(dx) >= EPSILON || Math.abs(dy) >= EPSILON) result[key] = { dx, dy };
  }
  return result;
}

/**
 * Whether anything displaces the generated layout, which is what a reset clears.
 * A card moved back by hand from where a placement held it is drawn at its
 * generated position, with no entry in `nodeOffsets`, and still carries that move
 * into the next layout; `placementOffsets` alone then says so.
 */
export const layoutDisplaced = (
  { nodeOffsets, placementOffsets }: { nodeOffsets: Readonly<NodeOffsets>; placementOffsets: Readonly<NodeOffsets> }
): boolean => Object.keys(nodeOffsets).length > 0 || Object.keys(placementOffsets).length > 0;

/** `offsets` with no entry for `key`. */
export function withoutOffset(offsets: Readonly<NodeOffsets>, key: string): NodeOffsets {
  const { [key]: _gone, ...rest } = offsets;
  return rest;
}

/** `own` less what `change` takes back of it: a change the other way shortens it, down to nothing. */
export const takenBack = (own: number, change: number): number =>
  own > 0 ? Math.min(own, Math.max(0, own + change)) : Math.max(own, Math.min(0, own + change));

/**
 * The reader's own displacements after a placement they asked for replaces
 * `before` with `after`. A node it moves back towards where the layout had it
 * loses that much of its displacement, so a later layout does not reopen a gap
 * the reader closed; what it moves any other way is the placement's.
 */
export function keptMoves(
  own: Readonly<NodeOffsets>, before: Readonly<NodeOffsets>, after: Readonly<NodeOffsets>
): NodeOffsets {
  const change = subtractOffsets(after, before), kept: NodeOffsets = Object.create(null);
  for (const [key, { dx, dy }] of Object.entries(own)) {
    const by = change[key] ?? REST;
    const left = { dx: takenBack(dx, by.dx), dy: takenBack(dy, by.dy) };
    if (Math.abs(left.dx) >= EPSILON || Math.abs(left.dy) >= EPSILON) kept[key] = left;
  }
  return kept;
}
