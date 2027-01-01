/**
 * Tile sizing. The display tile is the lattice a card is ruled with and the
 * unit a snapped gesture and an arrow step take; analysis stays
 * element-precise whatever it is.
 *
 * The setting (`gridTile`) is a tile extent in elements, the same on every axis,
 * because that is how a tiling is written down: "64 by 64", not "about 20 per
 * axis". Under auto (`null`) each axis takes a power of two near a twentieth of
 * its length. Either way the tile is capped at half the axis, so even the
 * coarsest setting leaves two tiles. It depends on the axis's extent and the
 * setting and nothing else. Two consequences are the point of it:
 *
 *   - an axis of one length is gridded alike on every card. `seq = 128` takes
 *     the same tile on Q and on the scores, so a snapped click selects the same
 *     rows on both. A square tile from each tensor's smaller axis gave `seq` 8
 *     on one card and 2 on the next.
 *   - nothing else in the graph moves it. The earlier rule coarsened tiles
 *     until a cell filled 5 canvas px, which tied every tile to the graph's
 *     scale and so to its largest tensor: editing `K` re-gridded tensors that
 *     have no `K`.
 *
 * Density is the renderer's concern instead: `grid.latticeStride` draws every
 * 2nd, 4th... boundary when cells are too small on screen, and the hover
 * outline shows the tile a click takes.
 *
 * Card size is a separate axis from tile size, and it is a property of the
 * *graph*, not of the tensor: `graphScale` picks one px-per-element for every
 * card, so a dimension two tensors share is drawn at the same physical length in
 * both. That is what makes a matmul's contraction dimension readable as one
 * axis. Sizing each card to its own budget instead (the obvious thing) renders
 * A[M,K] and B[K,N] with two different lengths for K, and the user reads
 * "different granularity" where the truth is "same axis". Folding part of the
 * graph changes the scale and draws some weights small: see `drawing-scale.ts`.
 */

/** @internal Policy details are exported so tiling invariants can be tested directly. */
/** The auto tile as a fraction of its axis: about 20 tiles across. */
export const AUTO_TILE_FRACTION = 0.05;

/** The canvas grid setting: a tile extent in elements, or null for auto. */
export type GridTile = number | null;

/** Whether a value read from a link or a file is a setting the control can
 * show. Powers of two only: every stop is one, and so is every auto tile. */
export const isGridTile = (value: unknown): value is GridTile =>
  value === null ||
  (Number.isSafeInteger(value) && (value as number) >= 1 && Number.isInteger(Math.log2(value as number)));

/** Px budget for the widest / tallest tensor in the graph. Soft: the floors
 * below may override them, because a tensor nobody can see is worse than a
 * tensor that needs a pan. */
export const MAX_GRAPH_W = 300;
export const MAX_GRAPH_H = 430;
/** The smallest tensor side must stay at least this tall/wide. */
export const MIN_SIDE_PX = 14;
/** Cap on pixels per element, so a tiny graph does not blow up to fill the view. */
export const MAX_ELEM_PX = 15;
/** Absolute floor on px per element, so a huge graph still draws something. */
const MIN_ELEM_PX = 0.18;
/** A degenerate axis (extent 1) is drawn at a fixed size: it has no length to
 * scale, and letting it vote on the global scale would peg `minD` at 1. */
export const DEGENERATE_SIDE_PX = 14;

/** Nearest power of two (in log space), at least 1. */
export function pow2Round(x: number): number {
  if (!(x > 0)) return 1;
  return Math.max(1, 2 ** Math.round(Math.log2(x)));
}

/** Largest power of two <= x, at least 1. */
export function pow2Floor(x: number): number {
  if (!(x >= 1)) return 1;
  return 2 ** Math.floor(Math.log2(x));
}

/** The extents actually drawn: rows and columns of the row-major 2-D view. */
export function planeExtents(
  shape: number[],
  rowAxis: number,
  colAxis: number
): { rows: number; cols: number } {
  return {
    rows: rowAxis >= 0 ? shape[rowAxis] : 1,
    cols: colAxis >= 0 ? shape[colAxis] : 1,
  };
}

/** The display tile on an axis of `extent`: the setting, or near a twentieth of
 * the axis under auto, and at most half the axis. */
export function axisTile(extent: number, gridTile: GridTile): number {
  if (extent <= 1) return 1;
  const wanted = gridTile ?? pow2Round(AUTO_TILE_FRACTION * extent);
  return Math.max(1, Math.min(wanted, pow2Floor(extent / 2)));
}

/** The display tile on every axis of `shape`; consumers take the axes they draw. */
export function displayTile(shape: readonly number[], gridTile: GridTile): number[] {
  return shape.map((extent) => axisTile(extent, gridTile));
}

/**
 * Px per element for the ENTIRE graph, so equal dimensions render at equal
 * lengths wherever they appear. O(#tensors), computed once per resolved graph.
 *
 * The largest tensor sets the budget; the smallest *non-degenerate* side then
 * raises the scale if the budget would make it invisible. Degenerate axes are
 * excluded deliberately: they are drawn at a fixed `DEGENERATE_SIDE_PX` and have
 * no length to preserve, so counting them would peg `minD` at 1 and force the
 * whole graph to the `MAX_ELEM_PX` cap, one bias vector would blow every card
 * up by an order of magnitude.
 */
export function graphScale(planes: { rows: number; cols: number }[]): number {
  let maxR = 1;
  let maxC = 1;
  let minD = Infinity;
  for (const { rows, cols } of planes) {
    maxR = Math.max(maxR, rows);
    maxC = Math.max(maxC, cols);
    if (rows > 1) minD = Math.min(minD, rows);
    if (cols > 1) minD = Math.min(minD, cols);
  }
  const fit = Math.min(MAX_GRAPH_W / maxC, MAX_GRAPH_H / maxR);
  // no non-degenerate axis anywhere: nothing to keep visible, so the budget wins
  const need = Number.isFinite(minD) ? MIN_SIDE_PX / minD : 0;
  return Math.min(MAX_ELEM_PX, Math.max(fit, need, MIN_ELEM_PX));
}

/**
 * On-screen size of a tensor's grid, in CSS pixels, at the graph's scale `px`.
 * Depends **only on the tensor's shape and `px`** (never on the tile size) so
 * changing detail re-lattices the card in place instead of resizing it. Aspect
 * ratio follows the tensor.
 */
export function cardPx(rows: number, cols: number, px: number): { w: number; h: number } {
  return {
    w: cols === 1 ? DEGENERATE_SIDE_PX : Math.max(3, Math.round(cols * px)),
    h: rows === 1 ? DEGENERATE_SIDE_PX : Math.max(3, Math.round(rows * px)),
  };
}

/** Every drawn axis length in the graph, once, shortest first. */
function drawnExtents(planes: { rows: number; cols: number }[]): number[] {
  return [...new Set(planes.flatMap(({ rows, cols }) => [rows, cols]).filter((e) => e > 1))].sort((a, b) => a - b);
}

/**
 * The control's stops: auto, then the powers of two up to half the longest axis
 * the graph draws. A larger one would be capped on every axis and tile alike.
 */
export function gridTileStops(planes: { rows: number; cols: number }[]): GridTile[] {
  const longest = Math.max(1, ...drawnExtents(planes));
  const stops: GridTile[] = [null, 1];
  for (let tile = 2; tile <= longest / 2; tile *= 2) stops.push(tile);
  return stops;
}

/** The stop that shows a setting. One chosen on a graph with longer axes is
 * capped here to the coarsest stop, which tiles this graph identically. */
export function gridTileIndex(stops: readonly GridTile[], gridTile: GridTile): number {
  const exact = stops.indexOf(gridTile);
  return exact >= 0 ? exact : stops.length - 1;
}

/** A setting as the tile it draws, `4×4`: a bare count of elements would read as
 * the tile's total, which is what the tile list counts. Auto names the extents
 * it settles on, shortest to longest axis, since those differ between axes. */
export function gridTileLabel(gridTile: GridTile, planes: { rows: number; cols: number }[]): string {
  if (gridTile !== null) return `${gridTile}×${gridTile}`;
  const tiles = drawnExtents(planes).map((extent) => axisTile(extent, null));
  if (!tiles.length) return "auto";
  const [least, most] = [tiles[0], tiles[tiles.length - 1]];
  return `auto · ${least === most ? least : `${least}–${most}`}`;
}
