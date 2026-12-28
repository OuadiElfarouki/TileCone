import { describe, expect, it } from "vitest";
import { frameCountText, frameLabelBox, frameLabelContent, frameLabels, FRAME_LABEL_INSET } from "../../../src/view/graph/frame-label";
import { FRAME_LABEL_H, FRAME_PAD } from "../../../src/view/graph/frames";
import type { PlacedGraphNode } from "../../../src/view/graph/graph-scene";
import { MIN_LEGIBLE_PX, overviewLabels } from "../../../src/view/graph/overview-labels";

const frame = { x: 100, y: 100, w: 400, h: 300 };
const box = (kind: "op" | "tensor", id: string, x: number, y: number, w = 40, h = 20): PlacedGraphNode =>
  ({ kind, id, x, y, w, h });

describe("frame label room", () => {
  it("fills the tab at full size, inset from the frame's left edge", () => {
    const label = frameLabelBox(frame, 1);
    expect(label).toMatchObject({ x: frame.x + FRAME_LABEL_INSET, y: frame.y - FRAME_LABEL_H / 2, h: FRAME_LABEL_H, overview: false, legible: true });
    expect(label.w).toBe(frame.w - 2 * FRAME_LABEL_INSET);
  });

  it("grows upward only, to its counter-scaled size, with its bottom above the members", () => {
    for (const scale of [0.7, 0.5, 0.3, 0.2, 0.137]) {
      const label = frameLabelBox(frame, scale);
      expect(label.y + label.h).toBe(frame.y + FRAME_LABEL_H / 2);
      expect(label.y + label.h).toBeLessThan(frame.y + FRAME_PAD);
      expect(label.legible).toBe(true);
    }
    expect(frameLabelBox(frame, 0.3).font * 0.3).toBeCloseTo(10);
  });

  it("stops below a node or a frame outside it, and is too small to read when that leaves no room", () => {
    const above = box("tensor", "T", 120, frame.y - 60, 40, 30);
    const label = frameLabelBox(frame, 0.3, [above]);
    expect(label.y).toBeGreaterThanOrEqual(above.y + above.h);
    expect(label.font * 0.3).toBeLessThan(10);
    // With its text known, the label takes the frame's right end, which has room.
    const moved = frameLabelBox(frame, 0.3, [above], { name: "Q", count: 3 });
    expect(moved.x).toBeGreaterThan(frame.x + FRAME_LABEL_INSET);
    expect(moved.x + moved.w).toBeCloseTo(frame.x + frame.w - FRAME_LABEL_INSET);
    expect(moved.font * 0.3).toBeCloseTo(10);
    // Clear of the label's span, a node does not limit it.
    expect(frameLabelBox(frame, 0.3, [box("tensor", "T", 600, frame.y - 60, 40, 55)]).font * 0.3).toBeCloseTo(10);
    const tight = frameLabelBox(frame, 0.15, [box("tensor", "T", 120, frame.y - 60, 40, 60 - FRAME_LABEL_H / 2)]);
    expect(tight.h).toBe(FRAME_LABEL_H);
    expect(tight.legible).toBe(tight.font * 0.15 >= MIN_LEGIBLE_PX);
    expect(tight.legible).toBe(false);
  });
});

describe("frame label text", () => {
  it("says the name and the count at full size", () => {
    const label = frameLabelBox(frame, 1);
    expect(frameLabelContent(label, "Q projection", 3).text).toBe("full");
    expect(frameCountText(3)).toBe("3 ops");
    expect(frameCountText(1)).toBe("1 op");
  });

  it("says the name, else the count, else the name cut short when zoomed out", () => {
    const label = frameLabelBox(frame, 0.5);
    const name = frameLabelContent(label, "Q", 3);
    expect(name.text).toBe("name");
    expect(name.w).toBeLessThan(label.w);
    expect(frameLabelContent(label, "a rather long name for a group of operations", 3).text).toBe("count");
    expect(frameLabelContent({ ...label, w: 60 }, "a rather long name", 3).text).toBe("clipped");
    expect(frameLabelContent({ ...label, w: 5 }, "a rather long name", 3).text).toBe("none");
    expect(frameLabelContent({ ...label, legible: false }, "Q", 3).text).toBe("none");
  });
});

describe("frame labels among the overview labels", () => {
  const nodes = [box("op", "a", 150, 150, 60, 30), box("tensor", "A", 250, 150, 120, 120), box("op", "outside", 100, 20, 60, 30)];
  const scene = { nodes, frames: [{ key: "a", rect: frame, nodes: ["n:a", "t:A"] }] };

  it("leaves out the frame's own members when finding its room", () => {
    const [label] = frameLabels(scene, 0.5, new Map([["a", { name: "Q", count: 2 }]]));
    expect(label).toMatchObject({ key: "a", name: "Q", count: 2 });
    expect(label.request.rect.w).toBeLessThan(label.box.w);
    expect(label.request.right).toBe(frame.x + frame.w - FRAME_LABEL_INSET);
  });

  it("is reserved before operation labels and moves aside for a tensor name", () => {
    const [label] = frameLabels(scene, 0.5, new Map([["a", { name: "Q", count: 2 }]]));
    const free = overviewLabels(nodes, 0.5, { a: "einsum", A: "A" }, {}, {}, [label.request]);
    expect(free.frames.get("a")).toEqual({ x: label.request.rect.x, w: label.request.rect.w });

    // A tensor name across the label's left end sends it to the frame's right.
    const blocked = [...nodes, box("tensor", "B", frame.x + 4, frame.y + 6, 60, 60)];
    const moved = overviewLabels(blocked, 0.5, { a: "einsum", A: "A", B: "B" }, {}, {}, [label.request]).frames.get("a")!;
    expect(moved.x).toBeGreaterThan(label.request.rect.x);
    expect(moved.x + moved.w).toBeCloseTo(label.request.right);
  });

  it("is never covered by an operation label", () => {
    // An operation just under the tab whose label would sit across it.
    const op = box("op", "b", frame.x + 4, frame.y + FRAME_PAD, 30, 6);
    const [label] = frameLabels({ nodes: [op], frames: [{ key: "a", rect: frame, nodes: ["n:b"] }] }, 0.3,
      new Map([["a", { name: "Q", count: 1 }]]));
    const placed = overviewLabels([op], 0.3, { b: "einsum" }, {}, {}, [label.request]).ops.get("b")!;
    // Across the node, its first choice, would cover the frame label; it goes below the node instead.
    expect(placed.dy).toBeGreaterThan(op.h);
    expect(op.y + placed.dy).toBeGreaterThanOrEqual(label.request.rect.y + label.request.rect.h);
  });
});
