/**
 * The canvas grid as each tensor takes it: one setting for the whole graph
 * (`gridTile`), and a tile per named size (`axisTiles`) that outranks it.
 *
 * A tile chosen for `M` holds on every axis whose extent the resolver proved to
 * be `M`, on every card, because that is what tiling a dimension means: rows of
 * `A` and rows of `C = A @ B` are cut in the same places. Two axes that are
 * merely the same length are not joined, and an axis with no proven symbol
 * follows the graph-wide setting.
 *
 * A tensor's own tile (`ViewCfg.tile`) outranks both, in `gestureTile`.
 */

import { compareDims, dimCache } from "../../core/dim-algebra";
import type { ResolvedGraph } from "../../core/graph";
import { viewAxes, type ViewCfg } from "./tensor-view";
import { axisTile, type GridTile } from "./tiling";

export type CanvasGrid = {
  gridTile: GridTile;
  /** Tile extents by named size, spelled as `namedSizes` spells it. */
  axisTiles: Readonly<Record<string, number>>;
};

const spellings = new WeakMap<ResolvedGraph, ReadonlyMap<string, string>>();

/**
 * Every symbolic extent the graph writes, against the one spelling used for it.
 * `H*D`, `D*H` and an `E` defined as either are one size and must share a tile;
 * the shortest spelling, then the first written, stands for the three.
 */
export function namedSizes(resolved: ResolvedGraph): ReadonlyMap<string, string> {
  const known = spellings.get(resolved);
  if (known) return known;
  const context = { definitions: resolved.derived, cache: dimCache() };
  const groups: string[][] = [];
  const seen = new Set<string>();
  for (const tensor of Object.values(resolved.tensors))
    tensor.symShape.forEach((sym, axis) => {
      if (typeof sym !== "string" || !tensor.symProven[axis] || seen.has(sym)) return;
      seen.add(sym);
      const group = groups.find(([first]) => compareDims(first, sym, context) === "same");
      if (group) group.push(sym);
      else groups.push([sym]);
    });
  const names = new Map<string, string>();
  for (const group of groups) {
    const name = group.reduce((best, sym) => (sym.length < best.length ? sym : best));
    for (const sym of group) names.set(sym, name);
  }
  spellings.set(resolved, names);
  return names;
}

/** The named size of one axis, or null where nothing proves one. */
function sizeOf(resolved: ResolvedGraph, tensorId: string, axis: number): string | null {
  const { symShape, symProven } = resolved.tensors[tensorId];
  const sym = symShape[axis];
  return typeof sym === "string" && symProven[axis] ? namedSizes(resolved).get(sym) ?? null : null;
}

/** The tile the canvas grid gives each axis of a tensor. A size's own tile is
 * taken as typed, up to the whole axis; the half-axis cap is the slider's. */
export function canvasTile(resolved: ResolvedGraph, tensorId: string, grid: CanvasGrid): number[] {
  return resolved.tensors[tensorId].resolved.map((extent, axis) => {
    const size = sizeOf(resolved, tensorId, axis);
    const chosen = size === null ? undefined : grid.axisTiles[size];
    return chosen === undefined ? axisTile(extent, grid.gridTile) : Math.max(1, Math.min(chosen, extent));
  });
}

/** The sizes a tile can be chosen for: those some card draws, in the order the
 * graph writes them, and any that already has one, so it can be cleared. */
export function gridSizes(
  resolved: ResolvedGraph,
  viewCfgs: Readonly<Record<string, ViewCfg>>,
  axisTiles: CanvasGrid["axisTiles"]
): { size: string; extent: number }[] {
  const found = new Map<string, number>();
  for (const { id, resolved: shape } of Object.values(resolved.tensors)) {
    const { rowAxis, colAxis } = viewAxes(shape, viewCfgs[id]);
    shape.forEach((extent, axis) => {
      const size = sizeOf(resolved, id, axis);
      if (size === null || found.has(size)) return;
      const drawn = (axis === rowAxis || axis === colAxis) && extent > 1;
      if (drawn || axisTiles[size] !== undefined) found.set(size, extent);
    });
  }
  return [...found].map(([size, extent]) => ({ size, extent }));
}

/** The planes the slider still decides: an axis whose size has its own tile
 * counts as one element, and a card with its own grid is left out. */
export function sliderPlanes(
  resolved: ResolvedGraph,
  viewCfgs: Readonly<Record<string, ViewCfg>>,
  axisTiles: CanvasGrid["axisTiles"]
): { rows: number; cols: number }[] {
  return Object.values(resolved.tensors).flatMap(({ id, resolved: shape }) => {
    if (viewCfgs[id]?.tile) return [];
    const { rowAxis, colAxis } = viewAxes(shape, viewCfgs[id]);
    const left = (axis: number) => {
      const size = axis < 0 ? null : sizeOf(resolved, id, axis);
      return axis < 0 || (size !== null && axisTiles[size] !== undefined) ? 1 : shape[axis];
    };
    return [{ rows: left(rowAxis), cols: left(colAxis) }];
  });
}

/** The tiles that still name a size of this graph. A size that is gone has no
 * axis to grid, and nothing on screen could clear it. */
export function carriedAxisTiles(
  resolved: ResolvedGraph,
  axisTiles: Readonly<Record<string, number>>
): Record<string, number> {
  const names = namedSizes(resolved);
  const kept = Object.create(null) as Record<string, number>;
  for (const [size, tile] of Object.entries(axisTiles)) {
    const name = names.get(size);
    if (name !== undefined) kept[name] = tile;
  }
  return kept;
}
