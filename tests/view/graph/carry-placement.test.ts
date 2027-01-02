import { describe, expect, it } from "vitest";
import { carriedOffsets, clear, roomForNode } from "../../../src/view/graph/carry-placement";
import { NODE_GAP, rectsOverlap } from "../../../src/view/graph/graph-geometry";
import type { PlacedGraphNode } from "../../../src/view/graph/graph-scene";

const node = (id: string, x: number, y: number, w: number, h: number, kind: "tensor" | "op" = "tensor"): PlacedGraphNode =>
  ({ id, kind, x, y, w, h });
const drawn = (entries: [string, number, number, number, number][]) =>
  new Map(entries.map(([key, x, y, w, h]) => [key, { x, y, w, h }]));
const placed = (base: PlacedGraphNode[], offsets: Record<string, { dx: number; dy: number }>) =>
  base.map((n) => {
    const o = offsets[`${n.kind === "tensor" ? "t" : "n"}:${n.id}`] ?? { dx: 0, dy: 0 };
    return { x: n.x + o.dx, y: n.y + o.dy, w: n.w, h: n.h };
  });

describe("making room for requested card sizes", () => {
  it("anchors the chosen card, clears its neighbours and preserves a distant node", () => {
    const base = [node("A", 100, 100, 100, 100), node("op", 240, 120, 64, 30, "op"), node("B", 350, 100, 100, 100), node("far", 1200, 1200, 100, 100)];
    const offsets = roomForNode(base, { "t:A": { dx: 30, dy: -40 } }, "t:A", { "t:A": { w: 400, h: 300 } });
    expect(offsets["t:A"]).toEqual({ dx: 30, dy: -40 });
    expect(offsets["t:far"]).toBeUndefined();
    const rects = placed(base.map((n) => n.id === "A" ? { ...n, w: 400, h: 300 } : n), offsets);
    for (const [i, a] of rects.entries()) for (const b of rects.slice(i + 1)) expect(rectsOverlap(a, b)).toBe(false);
  });
  it("moves only nodes that overlap, even where a displaced node lands beside one that does not", () => {
    // A's requested card covers N; N's shortest way out is up, onto M, which overlaps nothing.
    const base = [node("A", 0, 0, 100, 100), node("N", 150, 0, 100, 100), node("M", 150, -200, 100, 100)];
    const offsets = roomForNode(base, {}, "t:A", { "t:A": { w: 300, h: 400 } });
    expect(offsets["t:M"]).toBeUndefined();
    expect(offsets["t:N"]).toBeDefined();
    const rects = placed(base.map((n) => n.id === "A" ? { ...n, w: 300, h: 400 } : n), offsets);
    for (const [i, a] of rects.entries()) for (const b of rects.slice(i + 1)) expect(rectsOverlap(a, b)).toBe(false);
  });
  it("leaves cards that are exactly a gap apart where they are", () => {
    // The places do not survive an offset exactly, which can leave the middle one a hair too little room.
    let seed = 5;
    const some = () => (seed = (seed * 48271) % 2147483647) / 2147483647 * 1000;
    for (let round = 0; round < 500; round++) {
      const base = ["0", "1", "2"].map((id) => node(id, some(), some(), 100, 100)), x = some(), y = some();
      const offsets = Object.fromEntries(base.map((n, k) => [`t:${n.id}`, { dx: x + k * (100 + NODE_GAP) - n.x, dy: y - n.y }]));
      const result = roomForNode([...base, node("far", 5000, 0, 100, 100)], offsets, "t:far", { "t:far": { w: 300, h: 300 } });
      for (const { id } of base)
        expect(Math.hypot(result[`t:${id}`].dx - offsets[`t:${id}`].dx, result[`t:${id}`].dy - offsets[`t:${id}`].dy)).toBeLessThan(1e-5);
    }
  });
  it("settles a dense graph at all requested sizes without moving the anchor", () => {
    const base = Array.from({ length: 80 }, (_, i) => node(String(i), i * 150, 0, 100, 100));
    const sizes = Object.fromEntries(base.map((n) => [`t:${n.id}`, { w: n.id === "0" ? 1800 : 130, h: n.id === "0" ? 1000 : 130 }]));
    const offsets = roomForNode(base, {}, "t:0", sizes);
    expect(offsets["t:0"]).toBeUndefined();
    const rects = placed(base.map((n) => ({ ...n, ...sizes[`t:${n.id}`] })), offsets);
    for (const [i, a] of rects.entries()) for (const b of rects.slice(i + 1)) expect(rectsOverlap(a, b)).toBe(false);
  });
});

describe("the nearest free place", () => {
  const square = (x: number, y: number, size = 100) => ({ x, y, w: size, h: size });

  it("is where the rect is, when nothing is near", () => {
    expect(clear(square(0, 0), [square(100 + NODE_GAP, 0)])).toEqual(square(0, 0));
  });

  it("is found between close neighbours, where short moves alone would go back and forth", () => {
    // Too narrow a gap for the card on its own row: the nearest place is above or below, not past the row.
    const row = Array.from({ length: 20 }, (_, i) => square(i * 130, 0));
    expect(clear({ x: 180, y: 0, w: 110, h: 100 }, row)).toEqual({ x: 180, y: 100 + NODE_GAP, w: 110, h: 100 });
  });

  it("is free, and no free place on a grid is nearer", () => {
    let seed = 11;
    const below = (n: number) => (seed = (seed * 48271) % 2147483647) % n;
    for (let round = 0; round < 60; round++) {
      const placed = Array.from({ length: 1 + below(8) }, () => ({ x: below(300), y: below(300), w: 10 + below(90), h: 10 + below(90) }));
      const start = { x: below(300), y: below(300), w: 10 + below(60), h: 10 + below(60) };
      const free = (rect: typeof start) => !placed.some((other) => rectsOverlap(rect, other));
      const found = clear(start, placed), far = Math.hypot(found.x - start.x, found.y - start.y);
      expect(free(found)).toBe(true);
      for (let x = start.x - 400; x <= start.x + 400; x += 5) for (let y = start.y - 400; y <= start.y + 400; y += 5)
        if (Math.hypot(x - start.x, y - start.y) < far - 1e-9) expect(free({ ...start, x, y })).toBe(false);
    }
  });
});

describe("keeping nodes in place across a size-only run", () => {
  it("holds an unchanged node where it was drawn, wherever the new layout put it", () => {
    const base = [node("A", 0, 0, 100, 100)];
    const offsets = carriedOffsets(drawn([["t:A", 300, 40, 100, 100]]), base);
    expect(offsets["t:A"]).toEqual({ dx: 300, dy: 40 });
  });

  it("shrinks a card about the centre it was left at", () => {
    const base = [node("A", 0, 0, 50, 50)];
    const [rect] = placed(base, carriedOffsets(drawn([["t:A", 100, 100, 100, 100]]), base));
    expect(rect.x + rect.w / 2).toBe(150);
    expect(rect.y + rect.h / 2).toBe(150);
  });

  it("nudges a grown card clear of a neighbour that kept its size", () => {
    const base = [node("A", 0, 0, 300, 100), node("B", 400, 0, 100, 100)];
    const before = drawn([["t:A", 0, 0, 100, 100], ["t:B", 130, 0, 100, 100]]);
    const offsets = carriedOffsets(before, base);
    const [a, b] = placed(base, offsets);
    // The neighbour did not grow, so it stays exactly where it was.
    expect(b).toEqual({ x: 130, y: 0, w: 100, h: 100 });
    expect(rectsOverlap(a, b)).toBe(false);
    expect(rectsOverlap(a, b, NODE_GAP - 1e-6)).toBe(false);
  });

  it("leaves a node it has no record of at its generated position", () => {
    const base = [node("A", 10, 20, 50, 50), node("m", 90, 20, 30, 20, "op")];
    expect(carriedOffsets(drawn([["t:A", 10, 20, 50, 50]]), base)).toEqual({});
  });
});
