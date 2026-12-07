import { describe, expect, it } from "vitest";
import { Box, count } from "../../../src/core/region";
import { points } from "../../corpus/oracle";
import {
  coordinatePage,
  isTile,
  PlanError,
  tileBox,
  tileCoord,
  tileFamily,
  tileOrdinal,
  tiles,
  tileRange,
  tileVolume,
} from "../../../src/core/plan/tile-family";
import { randInt, rng } from "../../corpus/harness";

const randomShape = (r: () => number, rank: number) =>
  Array.from({ length: rank }, () => randInt(r, 1, 9));
const randomTile = (r: () => number, shape: number[]) =>
  shape.map((extent) => randInt(r, 1, extent + 3)); // sometimes wider than the axis

const meets = (a: Box, b: Box) => a.every((iv, axis) => iv.lo < b[axis].hi && b[axis].lo < iv.hi);
const within = (coord: number[], range: Box) =>
  coord.every((c, axis) => c >= range[axis].lo && c < range[axis].hi);

describe("a tile family covers its tensor", () => {
  it("places every element in exactly one tile, with shortened tails", () => {
    const r = rng(11);
    for (let trial = 0; trial < 200; trial++) {
      const shape = randomShape(r, randInt(r, 0, 4));
      const f = tileFamily("T", shape, randomTile(r, shape));
      const boxes = [...tiles(f)].map((coord) => tileBox(f, coord));
      const volume = shape.reduce((n, e) => n * e, 1);

      expect(boxes.length).toBe(f.count);
      // Disjoint and complete: the volumes sum to the tensor, and so does their union.
      expect(boxes.reduce((n, b) => n + count({ boxes: [b], exact: true, reasons: [] }), 0)).toBe(volume);
      expect(count({ boxes, exact: true, reasons: [] })).toBe(volume);
      for (const b of boxes)
        b.forEach(({ lo, hi }, axis) => {
          expect(lo).toBeLessThan(hi);
          expect(hi).toBeLessThanOrEqual(shape[axis]);
        });
    }
  });

  it("shortens the last tile on an axis the extent does not divide", () => {
    const f = tileFamily("T", [10, 4], [4, 4]);
    expect(f.grid).toEqual([3, 1]);
    expect(tileBox(f, [2, 0])).toEqual([{ lo: 8, hi: 10 }, { lo: 0, hi: 4 }]);
    expect(tileVolume(f, [2, 0])).toBe(8);
  });

  it("gives one tile per axis when the tile is wider than the axis", () => {
    const f = tileFamily("T", [3, 5], [8, 8]);
    expect(f.count).toBe(1);
    expect(tileBox(f, [0, 0])).toEqual([{ lo: 0, hi: 3 }, { lo: 0, hi: 5 }]);
  });

  it("has a single empty coordinate at rank 0", () => {
    const f = tileFamily("s", [], []);
    expect(f.count).toBe(1);
    expect([...tiles(f)]).toEqual([[]]);
    expect(tileBox(f, [])).toEqual([]);
    expect(tileRange(f, [])).toEqual([]);
  });

  it("enumerates row-major, and ordinals round-trip", () => {
    const f = tileFamily("T", [5, 7, 3], [2, 3, 2]);
    const all = [...tiles(f)];
    all.forEach((coord, i) => {
      expect(tileOrdinal(f, coord)).toBe(i);
      expect(tileCoord(f, i)).toEqual(coord);
      expect(isTile(f, coord)).toBe(true);
    });
    expect(isTile(f, [3, 0, 0])).toBe(false);
    expect(isTile(f, [0, 0])).toBe(false);
    expect(isTile(f, [0, 0.5, 0])).toBe(false);
  });
});

describe("the tile range a box meets", () => {
  it("are exactly the tiles sharing an element with it", () => {
    const r = rng(12);
    for (let trial = 0; trial < 300; trial++) {
      const shape = randomShape(r, randInt(r, 1, 4));
      const f = tileFamily("T", shape, randomTile(r, shape));
      const box: Box = shape.map((extent) => {
        const lo = randInt(r, 0, extent);
        return { lo, hi: randInt(r, lo + 1, extent + 1) };
      });
      const expected = [...tiles(f)].filter((coord) => meets(tileBox(f, coord), box));
      const range = tileRange(f, box);
      expect([...tiles(f)].filter((coord) => within(coord, range))).toEqual(expected);
    }
  });

  it("are none for an empty box", () => {
    const f = tileFamily("T", [8, 8], [2, 2]);
    const range = tileRange(f, [{ lo: 3, hi: 3 }, { lo: 0, hi: 8 }]);
    expect(range.some(({ lo, hi }) => hi <= lo)).toBe(true);
  });

  it("refuses a box outside the tensor", () => {
    const f = tileFamily("T", [8, 8], [2, 2]);
    expect(() => tileRange(f, [{ lo: 0, hi: 9 }, { lo: 0, hi: 1 }])).toThrow(/outside/);
    expect(() => tileRange(f, [{ lo: 0, hi: 1 }])).toThrow(/rank/);
  });
});

describe("tile validation", () => {
  const code = (fn: () => unknown) => {
    try {
      fn();
    } catch (e) {
      return (e as PlanError).code;
    }
    return null;
  };

  it("requires one positive integer extent per axis", () => {
    expect(code(() => tileFamily("T", [4, 4], [2]))).toBe("PLAN_TILE");
    expect(code(() => tileFamily("T", [4, 4], [2, 0]))).toBe("PLAN_TILE");
    expect(code(() => tileFamily("T", [4, 4], [2, -1]))).toBe("PLAN_TILE");
    expect(code(() => tileFamily("T", [4, 4], [2, 1.5]))).toBe("PLAN_TILE");
  });

  it("refuses a family whose tile count is past the safe integer range", () => {
    const huge = 2 ** 30;
    expect(code(() => tileFamily("T", [huge, huge], [1, 1]))).toBe("PLAN_SIZE");
  });
});


describe("coordinate pages", () => {
  it("matches exhaustive union ordering for overlapping boxes, empty axes and scalars", () => {
    const r = rng(72);
    for (let rank = 0; rank <= 3; rank++) {
      for (let trial = 0; trial < 30; trial++) {
        const boxes = Array.from({ length: 5 }, () => Array.from({ length: rank }, () => {
          const lo = randInt(r, 0, 4);
          return { lo, hi: lo + randInt(r, 0, 4) };
        }));
        const region = { boxes, exact: true, reasons: [] };
        const expected = [...points(region)].sort((a, b) => {
          for (let axis = 0; axis < rank; axis++) if (a[axis] !== b[axis]) return a[axis] - b[axis];
          return 0;
        });
        for (const offset of [0, 1, Math.floor(expected.length / 2), expected.length, expected.length + 1])
          for (const limit of [0, 1, 8, expected.length + 1])
            expect([...coordinatePage(region, offset, limit)]).toEqual(expected.slice(offset, offset + limit));
      }
    }
  });

  it("skips a trillion coordinates arithmetically", () => {
    const region = { boxes: [[{ lo: 0, hi: 1000000 }, { lo: 0, hi: 1000000 }]], exact: true, reasons: [] };
    expect([...coordinatePage(region, 999999999998, 8)]).toEqual([[999999, 999998], [999999, 999999]]);
  });
});
