import { Link, PropResult } from "./propagate";

/**
 * How a tensor in a cone is joined to the tile, counted over paths of links
 * (`Link`): chains of operand slots, each of which carried part of the cone.
 *
 * `depth` on a cone row is the shortest such path. When a tensor reaches the
 * tile along several paths, the shortest one hides the others: in
 * `Y = add(matmul(A, B), A)` a tile on `Y` reaches `A` directly and through the
 * product. So a reach states the shortest and the longest path, how many of
 * their operations compute rather than move data, and how many paths there
 * are. Several paths of one length still count: `matmul(X, X)` reaches `X`
 * through two slots.
 *
 * A path here is a chain of links, not the route of one element. A link is
 * made by the whole region on its source tensor, which is the union over every
 * path reaching it, so a chain of links need not carry one element end to end.
 * This counts the graph's connections within the cone, which is what a depth
 * reads as.
 */
export type Reach = {
  /** The fewest and the most operations on a path from the tile. */
  ops: readonly [number, number];
  /**
   * The fewest and the most computing operations on a path: those that do not
   * declare `movesData`. Each extreme is taken over all paths on its own, so
   * it need not lie on the path that gives `ops` its extreme.
   */
  computing: readonly [number, number];
  /** How many distinct paths of links join the tile to the tensor. */
  paths: bigint;
  /**
   * Every link on every counted path certainly exists. Otherwise a widened
   * region may have added links, so paths may be overcounted, and the shortest
   * one understated: the region on the row is then over-approximated too.
   */
  exact: boolean;
};

const AT_ROOT: Reach = { ops: [0, 0], computing: [0, 0], paths: 1n, exact: true };

/**
 * The reach of every tensor in a cone, from the links it carried. A root, a
 * tensor a tile is drawn on, is at zero; links into a root are not followed,
 * so with several roots a path starts at the last root it passes.
 */
export function coneReach(prop: PropResult): Map<string, Reach> {
  const roots = new Set(prop.roots);
  const incoming = new Map<string, Link[]>();
  for (const link of prop.links) {
    if (roots.has(link.to)) continue;
    const list = incoming.get(link.to);
    if (list) list.push(link);
    else incoming.set(link.to, [link]);
  }

  const memo = new Map<string, Reach | null>();
  const reachOf = (id: string): Reach | null => {
    if (memo.has(id)) return memo.get(id)!;
    if (roots.has(id)) {
      memo.set(id, AT_ROOT);
      return AT_ROOT;
    }
    let reach: Reach | null = null;
    for (const link of incoming.get(id) ?? []) {
      const from = reachOf(link.from);
      if (!from) continue;
      const step = link.movesData ? 0 : 1;
      const via: Reach = {
        ops: [from.ops[0] + 1, from.ops[1] + 1],
        computing: [from.computing[0] + step, from.computing[1] + step],
        paths: from.paths,
        exact: from.exact && link.exact,
      };
      reach = reach
        ? {
            ops: [Math.min(reach.ops[0], via.ops[0]), Math.max(reach.ops[1], via.ops[1])],
            computing: [
              Math.min(reach.computing[0], via.computing[0]),
              Math.max(reach.computing[1], via.computing[1]),
            ],
            paths: reach.paths + via.paths,
            exact: reach.exact && via.exact,
          }
        : via;
    }
    memo.set(id, reach);
    return reach;
  };

  const out = new Map<string, Reach>();
  for (const id of prop.tensors.keys()) {
    const reach = reachOf(id);
    if (reach) out.set(id, reach);
  }
  return out;
}
