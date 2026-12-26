/**
 * What a pointer gesture on a tensor card selects: the element range a drag
 * covers, the tile it takes on the hidden axes, and what a Plan-view gesture
 * does. Pure, so the card, the hover preview and tests share one definition.
 */

import { Box, iv, mergeReasons, Region } from "../../core/region";
import { CardCell, GridGeom, snapSpan } from "./grid";
import { ViewCfg } from "./tensor-view";
import { gestureTile, seedTile, tileSpanAt } from "./tile-spec";

/**
 * A drag between two drawn elements. On an unfolded card each end also names
 * its panel (`p0`, `p1`: hidden coordinates, full rank), so a drag can run
 * across panels as well as within one.
 */
export type CellDrag = { r0: number; c0: number; r1: number; c1: number; p0?: number[]; p1?: number[] };

/** A press at one element: a drag that has not moved yet. */
export const dragAt = (cell: CardCell): CellDrag =>
  ({ r0: cell.row, c0: cell.col, r1: cell.row, c1: cell.col, p0: cell.panel, p1: cell.panel });

/** Whether a drag ends in another tile than it began in, along one axis. */
function spansTilesOn(cfg: ViewCfg, geom: GridGeom, drag: CellDrag, axis: number): boolean {
  const crosses = (a: number, b: number, step: number) => Math.floor(a / step) !== Math.floor(b / step);
  const { r0, r1, c0, c1, p0, p1 } = drag;
  if (axis === geom.rowAxis) return crosses(r0, r1, geom.rowTile);
  if (axis === geom.colAxis) return crosses(c0, c1, geom.colTile);
  return !!geom.fold && !!p0 && !!p1 && crosses(p0[axis], p1[axis], cfg.tile?.[axis] ?? 1);
}

/** A press anywhere inside one snapped cell keeps the proposed tile, even
 * when the cell is clipped at the edge. Unfolded panels can share a tile. */
export function dragSpansTiles(cfg: ViewCfg, geom: GridGeom, drag: CellDrag): boolean {
  const on = (axis: number) => spansTilesOn(cfg, geom, drag, axis);
  return on(geom.rowAxis) || on(geom.colAxis) || (drag.p0 ?? []).some((_, axis) => on(axis));
}

/** Whether two cells name the same panel; cards that are not unfolded have one. */
export const samePanel = (a?: readonly number[], b?: readonly number[]): boolean =>
  a === b || (!!a && !!b && a.length === b.length && a.every((v, i) => v === b[i]));

/**
 * The exact tensor element under a card cell while inspecting a plan.
 *
 * Plan tiles have their own lattice, so display-lattice snapping must not
 * participate here. Hidden axes keep the same semantics as a one-element
 * selection: the active slice when sliced, and index zero when projected.
 */
/** @internal Pure interaction seam exported for plan-view tests. */
export function planElementFromCell(
  shape: number[],
  cfg: ViewCfg,
  geom: GridGeom,
  cell: CardCell
): number[] {
  return selectionBoxFromDrag(shape, cfg, geom, dragAt(cell), false).map((interval) => interval.lo);
}

/** Convert a visible-plane drag to the tensor region it visually promises.
 *
 * A gesture only names the two visible axes. On the others it takes the
 * tensor's tile at the hidden-axis position (`cfg.sliders`). Without a tile of
 * the tensor's own that is the view's reading: projection represents the union
 * across hidden axes, so a projection gesture selects their full extent, and
 * slice mode stays pinned to its sliders. A tile such as `H = 2` instead takes
 * the two heads containing the slider, in either mode, because the tile states
 * that extent explicitly.
 *
 * An unfolded card draws every hidden index, so there a drag names them as it
 * names rows and columns: the box spans the two ends' panels on each hidden
 * axis, snapped to the tensor's tile like any other axis. Like every drag it
 * is the box its corners bound - a drag from late in one panel to early in the
 * next takes that column range in both, which is what the rubber band paints. */
/** @internal Pure interaction seam exported for tensor-card tests. */
export function selectionBoxFromDrag(
  shape: number[],
  cfg: ViewCfg,
  geom: GridGeom,
  drag: CellDrag,
  snapToGrid: boolean
): Box {
  const [rLo, rHi] = snapToGrid
    ? snapSpan(drag.r0, drag.r1, geom.rowTile, geom.rows)
    : [Math.min(drag.r0, drag.r1), Math.max(drag.r0, drag.r1) + 1];
  const [cLo, cHi] = snapToGrid
    ? snapSpan(drag.c0, drag.c1, geom.colTile, geom.cols)
    : [Math.min(drag.c0, drag.c1), Math.max(drag.c0, drag.c1) + 1];
  // The display tile only matters on the visible axes, which were settled
  // above, so any value serves as the fallback here.
  const tile = gestureTile(shape, cfg, shape.map(() => 1));
  return shape.map((extent, ax) => {
    if (ax === geom.rowAxis) return iv(rLo, rHi);
    if (ax === geom.colAxis) return iv(cLo, cHi);
    if (geom.fold && drag.p0 && drag.p1) {
      const [lo, hi] = snapToGrid
        ? snapSpan(drag.p0[ax], drag.p1[ax], tile[ax], extent)
        : [Math.min(drag.p0[ax], drag.p1[ax]), Math.max(drag.p0[ax], drag.p1[ax]) + 1];
      return iv(lo, hi);
    }
    const at = tileSpanAt(cfg.sliders[ax] ?? 0, tile[ax], extent);
    return iv(at.lo, at.hi);
  });
}

/** Combine exactness across every cone currently visible on a tensor card. */
/** @internal Pure rendering seam exported for deterministic canvas tests. */
export function visibleApproximation(...regions: (Region | undefined)[]): {
  approximate: boolean;
  reasons: string[];
} {
  const inexact = regions.filter((region): region is Region => !!region && !region.exact);
  return {
    approximate: inexact.length > 0,
    reasons: mergeReasons(...inexact.map((region) => region.reasons)),
  };
}

/**
 * What a gesture in the Plan view does.
 *
 * A tensor is divided once. While it has no tiling, a drag draws the tile the
 * whole tensor is covered by and a press within one cell takes the proposed
 * one. Once it has a tiling, every gesture inspects the task under the press:
 * redrawing would move the lattice under the reader mid-study and change what
 * the figures beside it are about. Dividing it differently is a deliberate act,
 * by clearing the tiling or typing the extents.
 *
 * A drag always snaps to the drawn lattice, whatever the snap toggle says. An
 * extent is a quantity here, not a highlight, and `73 x 128` from wherever a
 * pointer stopped is not a tiling anyone chose.
 */
/** @internal Pure interaction seam exported for plan-view tests. */
export function planGesture(
  shape: number[],
  cfg: ViewCfg,
  geom: GridGeom,
  drag: CellDrag,
  tiled: boolean
): { kind: "inspect"; element: number[] } | { kind: "divide"; tile: number[]; element: number[] } {
  // The snapped span determines the tiling. The press determines which task
  // to inspect, even when the new lattice splits that span across tasks.
  const element = planElementFromCell(shape, cfg, geom, { row: drag.r0, col: drag.c0, panel: drag.p0 });
  if (tiled || !dragSpansTiles(cfg, geom, drag)) return { kind: "inspect", element };
  const box = selectionBoxFromDrag(shape, cfg, geom, drag, true);
  // The proposed tile: the drawn lattice on the visible axes, and the tensor's
  // own tile, else one element, on the others.
  const proposed = seedTile(shape, cfg, shape.map(() => 1));
  if (geom.rowAxis >= 0) proposed[geom.rowAxis] = geom.rowTile;
  if (geom.colAxis >= 0) proposed[geom.colAxis] = geom.colTile;
  // Each axis is decided alone. Where the drag stays in one tile it keeps that
  // tile's extent, since the box is cut short in the last tile of an axis.
  const tile = proposed.map((extent, axis) =>
    spansTilesOn(cfg, geom, drag, axis) ? box[axis].hi - box[axis].lo : extent);
  return { kind: "divide", tile, element };
}
