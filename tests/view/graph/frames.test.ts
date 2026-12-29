import { describe, expect, it } from "vitest";
import { EXAMPLES } from "../../../src/examples/index";
import { compileDSL } from "../../../src/parse/compiler";
import {
  constrainSetMotion, frameBounds, frameConflicts, frameRect, FRAME_PAD, keepFramesClean, operationsInRect, placeFrames,
} from "../../../src/view/graph/frames";
import { buildGraphScene, type PlacedGraphNode } from "../../../src/view/graph/graph-scene";
import { layoutArtifact } from "../../../src/worker/layout-jobs";

const attention = compileDSL(EXAMPLES.find((example) => example.name === "Multi-head attention")!.dsl).resolved;
const Q = ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"];
const framedLayout = () =>
  layoutArtifact(attention, 1, {}, { direction: "LR", folded: [], collapsed: [], framed: [{ key: Q[0], nodeIds: Q }] });

const box = (kind: "op" | "tensor", id: string, x: number, y: number, w = 40, h = 20): PlacedGraphNode =>
  ({ kind, id, x, y, w, h });

describe("frames in the layout", () => {
  it("frames an unfolded group's operations and the tensors folding it would hide", () => {
    const layout = framedLayout();
    expect(layout.frames).toEqual([{ key: Q[0], nodes: expect.arrayContaining(["n:einsum_Qp", "n:reshape_Q4", "n:permute_dims_Qh", "t:Qp", "t:Q4"]) }]);
    expect(layout.frames![0].nodes).toHaveLength(5);
    // Inputs and a tensor read outside stay out of the frame.
    expect(layout.frames![0].nodes).not.toContain("t:Qh");
    expect(layout.frames![0].nodes).not.toContain("t:X");
  });

  it("lays the group out so that no other node is drawn inside its frame", () => {
    const scene = buildGraphScene(framedLayout(), {});
    expect(scene.frames).toHaveLength(1);
    expect(frameConflicts(scene.nodes, framedLayout().frames!)).toEqual([]);
  });

  it("draws no cluster node of its own", () => {
    expect(framedLayout().nodes.some((node) => node.id.startsWith("frame:") || node.id.startsWith("ame:"))).toBe(false);
  });

  it("draws the same nodes with or without the frame", () => {
    const plain = layoutArtifact(attention, 1, {}, { direction: "LR", folded: [], collapsed: [] });
    expect(framedLayout().nodes.map((node) => node.id).sort()).toEqual(plain.nodes.map((node) => node.id).sort());
  });
});

describe("frame geometry", () => {
  it("pads the bounding box of what a frame holds, and its bounds take the label tab", () => {
    const rect = frameRect([{ x: 0, y: 0, w: 10, h: 10 }, { x: 30, y: 20, w: 10, h: 10 }])!;
    expect(rect).toEqual({ x: -FRAME_PAD, y: -FRAME_PAD, w: 40 + 2 * FRAME_PAD, h: 30 + 2 * FRAME_PAD });
    expect(frameBounds(rect).y).toBeLessThan(rect.y);
  });

  it("names an outside node inside a frame, with the frame's members", () => {
    const nodes = [box("op", "a", 0, 0), box("op", "b", 100, 0), box("op", "z", 50, 0)];
    expect(new Set(frameConflicts(nodes, [{ key: "a", nodes: ["n:a", "n:b"] }]))).toEqual(new Set(["n:a", "n:b", "n:z"]));
    expect(frameConflicts(nodes, [{ key: "a", nodes: ["n:a"] }])).toEqual([]);
  });

  it("names two frames over each other", () => {
    const nodes = [box("op", "a", 0, 0), box("op", "b", 30, 0)];
    expect(frameConflicts(nodes, [{ key: "a", nodes: ["n:a"] }, { key: "b", nodes: ["n:b"] }]).sort()).toEqual(["n:a", "n:b"]);
  });

  it("draws nodes that would break a frame where the layout put them", () => {
    const laidOut = [box("op", "a", 0, 0), box("op", "b", 100, 0), box("op", "z", 300, 0)];
    const moved = [laidOut[0], laidOut[1], { ...laidOut[2], x: 50 }];
    const clean = keepFramesClean(moved, laidOut, [{ key: "a", nodes: ["n:a", "n:b"] }]);
    expect(clean[2].x).toBe(300);
    expect(placeFrames(clean, [{ key: "a", nodes: ["n:a", "n:b"] }])[0].rect.w).toBe(140 + 2 * FRAME_PAD);
  });
});

describe("moving a set", () => {
  it("moves a set rigidly by the shortest distance any member may go", () => {
    const nodes = [box("op", "a", 0, 0), box("op", "b", 0, 100), box("op", "wall", 120, 100)];
    const went = constrainSetMotion(nodes, new Set(["n:a", "n:b"]), { x: 200, y: 0 });
    // b stops short of the wall; a, which nothing blocks, stops with it.
    expect(went.x).toBeLessThan(120);
    expect(went.x).toBeGreaterThan(0);
    expect(went.y).toBe(0);
  });

  it("stops a member dragged out of its frame before the frame grows over another node", () => {
    const nodes = [box("op", "a", 0, 0), box("op", "b", 60, 0), box("op", "z", 60, 80)];
    const frames = [{ key: "a", nodes: ["n:a", "n:b"] }];
    const went = constrainSetMotion(nodes, new Set(["n:b"]), { x: 0, y: 160 }, frames);
    const after = nodes.map((node) => node.id === "b" ? { ...node, y: node.y + went.y } : node);
    expect(went.y).toBeLessThan(160);
    expect(frameConflicts(after, frames)).toEqual([]);
  });

  it("keeps an outside node from entering a frame", () => {
    const nodes = [box("op", "a", 0, 0), box("op", "b", 200, 0), box("op", "z", 100, 200)];
    const frames = [{ key: "a", nodes: ["n:a", "n:b"] }];
    const went = constrainSetMotion(nodes, new Set(["n:z"]), { x: 0, y: -200 }, frames);
    const after = nodes.map((node) => node.id === "z" ? { ...node, y: node.y + went.y } : node);
    expect(frameConflicts(after, frames)).toEqual([]);
    expect(went.y).toBeLessThan(0);
  });

  it("stops at a frame however far one step asks to go, even where the far side is clear", () => {
    // z crosses the frame through the gap between a and b, which no node sweep sees.
    const nodes = [box("op", "a", 100, 0), box("op", "b", 100, 100), box("op", "z", 0, 50)];
    const frames = [{ key: "a", nodes: ["n:a", "n:b"] }];
    const left = frameRect([nodes[0], nodes[1]])!.x;
    for (const request of [100, 300, 1000]) {
      const went = constrainSetMotion(nodes, new Set(["n:z"]), { x: request, y: 0 }, frames);
      expect(went.x, `${request}`).toBeLessThanOrEqual(left - 40);
      expect(went.x, `${request}`).toBeGreaterThan(left - 40 - 2);
    }
  });

  it("slides a diagonal move along a frame rather than stopping it", () => {
    const nodes = [box("op", "a", 0, 0), box("op", "b", 60, 0), box("op", "z", 200, 0)];
    const frames = [{ key: "a", nodes: ["n:a", "n:b"] }];
    // b dragged right and down: the frame would reach z along x, while nothing limits y.
    const went = constrainSetMotion(nodes, new Set(["n:b"]), { x: 200, y: 50 }, frames);
    expect(went.x).toBeLessThan(200);
    expect(went.y).toBe(50);
    const after = nodes.map((node) => node.id === "b" ? { ...node, x: node.x + went.x, y: node.y + went.y } : node);
    expect(frameConflicts(after, frames)).toEqual([]);
  });
});

describe("rectangle", () => {
  it("takes the operation nodes it touches, not tensors", () => {
    const nodes = [box("op", "a", 0, 0), box("tensor", "t", 50, 0), box("op", "b", 200, 0)];
    expect(operationsInRect(nodes, { x: -5, y: -5, w: 100, h: 40 }).map((node) => node.id)).toEqual(["a"]);
  });
});
