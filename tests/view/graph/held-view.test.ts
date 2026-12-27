import { expect, it } from "vitest";
import type { PlacedGraphNode } from "../../../src/view/graph/graph-scene";
import { heldOffset } from "../../../src/view/graph/viewport";

const node = (id: string, x: number, y: number): PlacedGraphNode => ({ id, kind: "tensor", x, y, w: 10, h: 10 });
const view = { width: 200, height: 200 };

it("keeps the shared node nearest the middle where it is on screen", () => {
  const before = [node("near", 45, 45), node("gone", 50, 50), node("far", 300, 0)];
  const after = [node("near", 45, 245), node("far", 0, 0)];
  // At scale 2 the node centre (50, 50) is the middle; it moved down by 200.
  expect(heldOffset(before, after, { x: 0, y: 0, k: 2 }, view)).toEqual({ x: 0, y: -400 });
});

it("has nothing to hold when no node survives", () =>
  expect(heldOffset([node("a", 0, 0)], [node("b", 0, 0)], { x: 0, y: 0, k: 1 }, view)).toBeNull());
