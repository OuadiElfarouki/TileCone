import { compareText } from "../core/order";
import type { Reach } from "../core/reach";

const span = ([lo, hi]: readonly [number, number]) => (lo === hi ? `${lo}` : `${lo}–${hi}`);

/**
 * A cone row's reach in one short line: `1 op`, `3 ops · 1 computing`,
 * `1–2 ops · 2 paths`. The computing count is left out where every operation on
 * the paths computes, and the path count where there is one path, so a chain of
 * arithmetic reads as a plain depth.
 */
export function reachLabel(reach: Reach): string {
  const [lo, hi] = reach.ops;
  const parts = [`${span(reach.ops)} op${lo === 1 && hi === 1 ? "" : "s"}`];
  if (reach.computing[0] !== lo || reach.computing[1] !== hi)
    parts.push(`${span(reach.computing)} computing`);
  if (reach.paths > 1n) parts.push(`${reach.paths.toLocaleString("en-US")} paths`);
  return parts.join(" · ");
}

/** What the line counts, for its tooltip. */
export function reachTitle(reach: Reach): string {
  const [lo, hi] = reach.ops;
  const lines = [
    lo === hi
      ? `${lo} operation${lo === 1 ? "" : "s"} between this tensor and the tile, along this direction.`
      : `Between this tensor and the tile: ${lo} operation${lo === 1 ? "" : "s"} on the shortest path, ${hi} on the longest.`,
    `Computing operations, not counting layout changes and copies (permute, reshape, slice, concat, pad, broadcast, take, astype): ${span(reach.computing)}.`,
  ];
  if (reach.paths > 1n)
    lines.push(
      `${reach.paths.toLocaleString("en-US")} paths: the tensor reaches the tile through more than one operation or operand slot.`
    );
  if (!reach.exact)
    lines.push("Part of this cone is over-approximated, so some paths may not exist and the shortest may be longer.");
  return lines.join("\n");
}

/**
 * A cone's rows from the nearest tensor to the farthest: by the shortest path,
 * then the longest, then name. A tensor reached along paths of 1 and 2
 * operations comes after those reached only in 1 and before those at 2, so the
 * rows the tile reads or writes directly lead, and the graph inputs upstream,
 * or the last tensors downstream, close the list.
 */
export function nearestFirst<T extends { name: string; reach: Reach }>(rows: readonly T[]): T[] {
  return [...rows].sort(
    (a, b) => a.reach.ops[0] - b.reach.ops[0] || a.reach.ops[1] - b.reach.ops[1] || compareText(a.name, b.name)
  );
}
