import { describe, expect, it } from "vitest";
import { parseTileExtent, steppedTile, tileStops } from "../../../src/view/tensor/tile-stops";

describe("the stops of a tile extent", () => {
  it("are the powers of two below the axis, its divisors, and the whole axis", () => {
    expect(tileStops(16)).toEqual([1, 2, 4, 8, 16]);
    expect(tileStops(12)).toEqual([1, 2, 3, 4, 6, 8, 12]);
    expect(tileStops(77)).toEqual([1, 2, 4, 7, 8, 11, 16, 32, 64, 77]);
    expect(tileStops(1)).toEqual([1]);
    expect(tileStops(97)).toEqual([1, 2, 4, 8, 16, 32, 64, 97]);
  });

  it("list every divisor of a highly composite axis", () => {
    const stops = tileStops(720720);
    for (let d = 1; d <= 720720; d++) if (720720 % d === 0) expect(stops).toContain(d);
  });

  it("skip the divisors of an axis too long to factor quickly, keeping powers of two", () => {
    const extent = 2 ** 41 + 1;
    expect(tileStops(extent)).toEqual([...Array.from({ length: 42 }, (_, i) => 2 ** i), extent]);
  });

  it("are empty for an extent that is not a positive whole number", () => {
    expect(tileStops(0)).toEqual([]);
    expect(tileStops(2.5)).toEqual([]);
  });
});

describe("a step", () => {
  it("moves to the next stop, and from between stops to the nearest one that way", () => {
    expect(steppedTile(4, 12, "up")).toBe(6);
    expect(steppedTile(4, 12, "down")).toBe(3);
    expect(steppedTile(5, 12, "up")).toBe(6);
    expect(steppedTile(5, 12, "down")).toBe(4);
  });

  it("stops at the ends of the axis", () => {
    expect(steppedTile(12, 12, "up")).toBeNull();
    expect(steppedTile(1, 12, "down")).toBeNull();
    expect(steppedTile(5, 12, "first")).toBe(1);
    expect(steppedTile(5, 12, "last")).toBe(12);
    expect(steppedTile(12, 12, "last")).toBeNull();
  });

  it("comes back inside the axis from a tile past it", () => {
    expect(steppedTile(100, 64, "down")).toBe(64);
    expect(steppedTile(100, 64, "up")).toBeNull();
  });

  it("skips stops the owner does not allow", () => {
    const atLeast4 = (n: number) => n >= 4;
    expect(steppedTile(8, 16, "down", atLeast4)).toBe(4);
    expect(steppedTile(4, 16, "down", atLeast4)).toBeNull();
    expect(steppedTile(16, 16, "first", atLeast4)).toBe(4);
  });
});

it("reads only positive whole numbers as extents", () => {
  expect(parseTileExtent(" 27 ")).toBe(27);
  for (const bad of ["", "0", "-3", "2.5", "1e3", "x"]) expect(parseTileExtent(bad)).toBeNull();
});
