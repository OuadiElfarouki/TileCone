import { describe, expect, it } from "vitest";
import type { Reach } from "../../src/core/reach";
import { nearestFirst, reachLabel, reachTitle } from "../../src/view/reach";

const reach = (ops: [number, number], computing: [number, number], paths: bigint, exact = true): Reach => ({
  ops,
  computing,
  paths,
  exact,
});

describe("a cone row's reach in words", () => {
  it("reads as a plain depth for one path of arithmetic", () => {
    expect(reachLabel(reach([1, 1], [1, 1], 1n))).toBe("1 op");
    expect(reachLabel(reach([3, 3], [3, 3], 1n))).toBe("3 ops");
  });

  it("adds the computing count only where data movement lowers it", () => {
    expect(reachLabel(reach([2, 2], [1, 1], 1n))).toBe("2 ops · 1 computing");
    expect(reachLabel(reach([2, 3], [0, 1], 1n))).toBe("2–3 ops · 0–1 computing");
  });

  it("gives the range and the path count where paths reconverge", () => {
    expect(reachLabel(reach([1, 2], [1, 2], 2n))).toBe("1–2 ops · 2 paths");
    expect(reachLabel(reach([1, 1], [1, 1], 2n))).toBe("1 op · 2 paths");
  });

  it("says in the tooltip what is counted, and when paths may be overcounted", () => {
    const title = reachTitle(reach([1, 2], [1, 2], 2n, false));
    expect(title).toContain("1 operation on the shortest path, 2 on the longest");
    expect(title).toContain("2 paths");
    expect(title).toContain("over-approximated");
    expect(reachTitle(reach([1, 1], [1, 1], 1n))).not.toContain("paths");
  });
});

describe("the order of a cone's rows", () => {
  it("puts the shortest path first, then the longest, then the name", () => {
    const row = (name: string, ops: [number, number]) => ({ name, reach: reach(ops, ops, 1n) });
    const rows = [row("Z", [2, 2]), row("X", [1, 3]), row("B", [3, 3]), row("Wo", [1, 1]), row("A", [3, 3])];
    expect(nearestFirst(rows).map((r) => r.name)).toEqual(["Wo", "X", "Z", "A", "B"]);
  });
});
