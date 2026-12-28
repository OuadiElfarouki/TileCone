import { describe, expect, it } from "vitest";
import {
  appearRect, arrangeFrame, arrangeMoves, easeOut, foldGhost, mixRect, type ArrangeMotion,
} from "../../../src/view/graph/arrange-tween";
import type { PlacedGraphNode } from "../../../src/view/graph/graph-scene";

const node = (id: string, x: number, y: number, w = 40, h = 20): PlacedGraphNode => ({ id, kind: "op", x, y, w, h });

describe("easing", () => {
  it("runs from 0 to 1, leaving quickly, and clamps outside the run", () => {
    expect(easeOut(0)).toBe(0);
    expect(easeOut(1)).toBe(1);
    expect(easeOut(0.5)).toBeGreaterThan(0.5);
    expect(easeOut(-1)).toBe(0);
    expect(easeOut(2)).toBe(1);
  });
});

describe("interpolation", () => {
  it("moves every side linearly", () => {
    expect(mixRect({ x: 0, y: 0, w: 10, h: 10 }, { x: 10, y: 20, w: 30, h: 10 }, 0.5)).toEqual({ x: 5, y: 10, w: 20, h: 10 });
  });

  it("starts an appearing node at its own size on the origin's centre", () => {
    expect(appearRect({ x: 100, y: 50, w: 60, h: 40 }, { w: 20, h: 10 })).toEqual({ x: 120, y: 65, w: 20, h: 10 });
  });
});

describe("arrange frames", () => {
  const nodes = [node("a", 0, 0), node("b", 100, 0), node("c", 200, 0)];
  const final = { "n:b": { dx: 50, dy: 0 } };

  it("starts each node where it was drawn and ends where the final offsets put it", () => {
    const motion: ArrangeMotion = {
      from: new Map([["n:a", { x: 0, y: 0, w: 40, h: 20 }], ["n:b", { x: 100, y: 0, w: 40, h: 20 }]]),
      appearFrom: null, ghost: null,
    };
    const start = arrangeFrame(nodes, final, motion, 0).offsets;
    expect(start["n:b"]).toEqual({ dx: 0, dy: 0 });
    expect(arrangeFrame(nodes, final, motion, 0.5).offsets["n:b"].dx).toBeCloseTo(25);
    expect(arrangeFrame(nodes, final, motion, 1).offsets["n:b"].dx).toBeCloseTo(50);
    // A node not drawn before, with nothing to come out of, is at its place throughout.
    expect(start["n:c"]).toEqual({ dx: 0, dy: 0 });
    expect(arrangeFrame(nodes, final, motion, 0).appearing.size).toBe(0);
  });

  it("brings a node not drawn before out of the folded node's centre", () => {
    const motion: ArrangeMotion = { from: new Map(), appearFrom: { x: 190, y: 100, w: 100, h: 40 }, ghost: null };
    const { offsets, appearing } = arrangeFrame([node("c", 200, 0)], {}, motion, 0);
    expect(appearing.has("n:c")).toBe(true);
    // Centred on (240, 120) at its own size.
    expect(200 + offsets["n:c"].dx).toBeCloseTo(220);
    expect(0 + offsets["n:c"].dy).toBeCloseTo(110);
  });

  it("keeps the new size about a centre that moves, for a node that changed size", () => {
    const motion: ArrangeMotion = { from: new Map([["n:a", { x: 0, y: 0, w: 80, h: 20 }]]), appearFrom: null, ghost: null };
    const { offsets } = arrangeFrame([node("a", 0, 0)], {}, motion, 0);
    expect(offsets["n:a"].dx).toBeCloseTo(20);
  });

  it("says when nothing would be seen to move", () => {
    const still: ArrangeMotion = {
      from: new Map(nodes.map((n) => [`n:${n.id}`, { x: n.x, y: n.y, w: n.w, h: n.h }])), appearFrom: null, ghost: null,
    };
    expect(arrangeMoves(nodes, {}, still)).toBe(false);
    expect(arrangeMoves(nodes, final, still)).toBe(true);
    expect(arrangeMoves(nodes, {}, { ...still, ghost: { from: { x: 0, y: 0, w: 1, h: 1 }, to: "n:a" } })).toBe(true);
  });
});

describe("the fold ghost", () => {
  it("shrinks from the frame onto the node, fading, as the node scales from the frame's size to its own", () => {
    const frame = { x: 0, y: 0, w: 400, h: 100 }, to = { x: 150, y: 28, w: 100, h: 44 };
    const start = foldGhost(frame, to, 0), end = foldGhost(frame, to, 1);
    expect(start.rect).toEqual(frame);
    expect(start.opacity).toBe(1);
    expect(start.scale.x).toBeCloseTo(4);
    expect(start.scale.y).toBeCloseTo(100 / 44);
    expect(end.rect).toEqual(to);
    expect(end.opacity).toBe(0);
    expect(end.scale).toEqual({ x: 1, y: 1 });
  });
});
