/**
 * Regular tilings of a tensor: the unit an execution plan assigns work by.
 *
 * A tile family covers a whole tensor with boxes of one extent per axis. On an
 * axis the extent does not divide, the last tile is shorter. Every element
 * lies in exactly one tile.
 *
 * This is separate from the canvas lattice in `view/tensor/tiling.ts`, which is square,
 * follows zoom and display detail, and exists for drawing. A family belongs to
 * a plan and changes only when the plan does.
 *
 * Coordinates are enumerated lazily in row-major order. That order is how
 * tiles are listed, not an execution order.
 */

import { count, type Box, type Region } from "../region";

export type TileFamily = {
  readonly tensorId: string;
  /** The tensor's extent on each axis. */
  readonly shape: readonly number[];
  /** A full tile's extent on each axis. */
  readonly tile: readonly number[];
  /** Tiles along each axis: `ceil(shape / tile)`. */
  readonly grid: readonly number[];
  /** Total tiles, checked to be a safe integer. */
  readonly count: number;
};

export type PlanErrorCode =
  | "PLAN_UNKNOWN_TENSOR"
  | "PLAN_GRAPH_INPUT"
  | "PLAN_TILE"
  | "PLAN_SIZE"
  | "PLAN_UNPLANNED"
  | "PLAN_TASK"
  | "PLAN_BUDGET"
  | "PLAN_STEPS"
  | "PLAN_LIMIT"
  | "PLAN_RATES"
  | "PLAN_BINDING";

export class PlanError extends Error {
  constructor(
    public code: PlanErrorCode,
    message: string
  ) {
    super(message);
    this.name = "PlanError";
  }
}

/**
 * The tile of one box covering the whole tensor. A tile extent is positive, so
 * an empty axis takes extent 1; any extent there gives the same, no tiles.
 */
export function wholeTile(shape: readonly number[]): number[] {
  return shape.map((extent) => Math.max(1, extent));
}

/**
 * Tile `shape` with boxes of extent `tile`. A tile extent larger than its axis
 * gives one tile covering the whole axis.
 */
export function tileFamily(
  tensorId: string,
  shape: readonly number[],
  tile: readonly number[]
): TileFamily {
  if (tile.length !== shape.length)
    throw new PlanError(
      "PLAN_TILE",
      `"${tensorId}" has rank ${shape.length}, but its tile has rank ${tile.length}`
    );
  tile.forEach((extent, axis) => {
    if (!Number.isSafeInteger(extent) || extent < 1)
      throw new PlanError(
        "PLAN_TILE",
        `"${tensorId}" axis ${axis}: a tile extent must be a positive integer, not ${String(extent)}`
      );
  });
  const grid = shape.map((extent, axis) => Math.ceil(extent / tile[axis]));
  const count = grid.reduce((n, g) => n * g, 1);
  if (!Number.isSafeInteger(count))
    throw new PlanError("PLAN_SIZE", `"${tensorId}": ${count} tiles is past the safe integer range`);
  return { tensorId, shape: [...shape], tile: [...tile], grid, count };
}

/** The box a tile covers, shortened at the tensor's far edge. */
export function tileBox(f: TileFamily, coord: readonly number[]): Box {
  return coord.map((c, axis) => ({
    lo: c * f.tile[axis],
    hi: Math.min((c + 1) * f.tile[axis], f.shape[axis]),
  }));
}

/** The elements of every tile in a box of tile coordinates, shortened at the far edge. */
export function tilesBox(f: TileFamily, coords: Box): Box {
  return coords.map(({ lo, hi }, axis) => ({
    lo: lo * f.tile[axis],
    hi: Math.min(hi * f.tile[axis], f.shape[axis]),
  }));
}

/** Elements in one tile. */
export function tileVolume(f: TileFamily, coord: readonly number[]): number {
  return tileBox(f, coord).reduce((n, { lo, hi }) => n * (hi - lo), 1);
}

/** A tile's row-major position in its family: a stable key for one task. */
export function tileOrdinal(f: TileFamily, coord: readonly number[]): number {
  let ordinal = 0;
  for (let axis = 0; axis < f.grid.length; axis++) ordinal = ordinal * f.grid[axis] + coord[axis];
  return ordinal;
}

/** The coordinate of the tile at a row-major position. */
export function tileCoord(f: TileFamily, ordinal: number): number[] {
  return mixedRadix(f.grid, ordinal);
}

/** The row-major coordinate of position `ordinal` in a grid of `extents`. */
export function mixedRadix(extents: readonly number[], ordinal: number): number[] {
  const coord = new Array<number>(extents.length);
  for (let axis = extents.length - 1; axis >= 0; axis--) {
    coord[axis] = ordinal % extents[axis];
    ordinal = Math.floor(ordinal / extents[axis]);
  }
  return coord;
}

/** True when `coord` names a tile of the family. */
export function isTile(f: TileFamily, coord: readonly number[]): boolean {
  return (
    coord.length === f.grid.length &&
    coord.every((c, axis) => Number.isSafeInteger(c) && c >= 0 && c < f.grid[axis])
  );
}

/** Every tile, in row-major order. */
export function tiles(f: TileFamily): Generator<number[]> {
  return range(
    f.grid.map(() => 0),
    f.grid
  );
}

/** The tile-coordinate box met by an element-space box, without enumeration. */
export function tileRange(f: TileFamily, box: Box): Box {
  if (box.length !== f.shape.length)
    throw new Error(`"${f.tensorId}" has rank ${f.shape.length}, but the box has rank ${box.length}`);
  const lo: number[] = [];
  const hi: number[] = [];
  box.forEach(({ lo: a, hi: b }, axis) => {
    if (a < 0 || b > f.shape[axis])
      throw new Error(`"${f.tensorId}" axis ${axis}: [${a}, ${b}) is outside [0, ${f.shape[axis]})`);
    lo.push(Math.floor(a / f.tile[axis]));
    hi.push(b > a ? Math.ceil(b / f.tile[axis]) : lo[axis]);
  });
  return lo.map((a, axis) => ({ lo: a, hi: hi[axis] }));
}

/**
 * The coordinates of every tile some of `boxes` meets, as a region of tile
 * coordinates. Exact whatever the boxes are: it names exactly the tiles they
 * meet, even when the boxes are themselves a bound on a demand.
 */
export function tileCover(f: TileFamily, boxes: readonly Box[]): Region {
  return { boxes: boxes.map((b) => tileRange(f, b)), exact: true, reasons: [] };
}

/** A page of a union of coordinate boxes, unique and in row-major order.
 * Whole slabs are skipped by cardinality, including when the offset is near
 * the end of a huge range. No list of preceding coordinates is allocated. */
export function* coordinatePage(region: Region, offset: number, limit: number): Generator<number[]> {
  if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(limit) || limit < 0)
    throw new PlanError("PLAN_SIZE", "coordinate pages require non-negative safe integers");
  function* visit(boxes: readonly Box[], skip: number, take: number, prefix: number[]): Generator<number[]> {
    if (!boxes.length || !take) return;
    if (!boxes[0].length) { if (!skip) yield prefix; return; }
    const ends = [...new Set(boxes.flatMap((b) => [b[0].lo, b[0].hi]))].sort((a, b) => a - b);
    for (let i = 0; i + 1 < ends.length && take; i++) {
      const lo = ends[i], hi = ends[i + 1];
      const suffix = boxes.filter((b) => b[0].lo <= lo && b[0].hi >= hi).map((b) => b.slice(1));
      const perCoordinate = count({ boxes: suffix, exact: true, reasons: [] });
      if (!perCoordinate) continue;
      const slab = (hi - lo) * perCoordinate;
      if (skip >= slab) { skip -= slab; continue; }
      const start = lo + Math.floor(skip / perCoordinate);
      skip %= perCoordinate;
      for (let axis = start; axis < hi && take; axis++) {
        for (const coord of visit(suffix, skip, take, [...prefix, axis])) {
          yield coord;
          take--;
        }
        skip = 0;
      }
    }
  }
  yield* visit(region.boxes, offset, limit, []);
}

/** Every coordinate with `lo <= c < hi` on each axis, row-major; one empty coordinate at rank 0. */
export function* range(lo: readonly number[], hi: readonly number[]): Generator<number[]> {
  if (lo.some((l, axis) => l >= hi[axis])) return;
  const coord = [...lo];
  for (;;) {
    yield [...coord];
    let axis = coord.length - 1;
    while (axis >= 0) {
      if (++coord[axis] < hi[axis]) break;
      coord[axis] = lo[axis];
      axis--;
    }
    if (axis < 0) return;
  }
}
