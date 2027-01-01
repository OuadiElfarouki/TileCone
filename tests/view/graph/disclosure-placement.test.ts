import { describe, expect, it } from "vitest";
import { EXAMPLES } from "../../../src/examples/index";
import { compileDSL } from "../../../src/parse/compiler";
import {
  clearOfGrown, createdInPlace, foldedInPlace, groupMemberKeys, keptInPlace, makeRoom, placeGroupEdit, unfoldedInPlace,
} from "../../../src/view/graph/disclosure-placement";
import { frameBounds, frameConflicts, frameRect } from "../../../src/view/graph/frames";
import { NODE_GAP, rectsOverlap, type Rect } from "../../../src/view/graph/graph-geometry";
import { buildGraphScene, nodeKey, type BaseGraphLayout, type PlacedGraphNode } from "../../../src/view/graph/graph-scene";
import type { NodeOffsets } from "../../../src/view/graph/node-layout";
import { planesOf } from "../../../src/view/tensor/seeds";
import { graphScale } from "../../../src/view/tensor/tiling";
import { layoutArtifact } from "../../../src/worker/layout-jobs";

const attention = compileDSL(EXAMPLES.find((example) => example.name === "Multi-head attention")!.dsl).resolved;
const Q = ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"];
const unfolded = () => layoutArtifact(attention, 1, {}, {
  direction: "LR", folded: [], collapsed: [], framed: [{ key: Q[0], nodeIds: Q }],
});
const folded = () => layoutArtifact(attention, 1, {}, {
  direction: "LR", folded: [], collapsed: [{ key: Q[0], name: "Q", nodeIds: Q }],
});
const drawnOf = (layout: BaseGraphLayout, offsets = {}) => {
  const scene = buildGraphScene(layout, offsets);
  return { scene, drawn: new Map(scene.nodes.map((node) => [nodeKey(node.kind, node.id), node])) };
};

describe("folding in place", () => {
  it("keeps every other node where it was drawn and puts the group's node in its frame", () => {
    const before = drawnOf(unfolded());
    const after = folded();
    const offsets = foldedInPlace(before.drawn, after.nodes, `n:group:${Q[0]}`, before.scene.frames[0].rect);
    const { drawn } = drawnOf(after, offsets);
    for (const [key, rect] of drawn) {
      if (key === `n:group:${Q[0]}`) {
        const frame = before.scene.frames[0].rect;
        expect(rect.x + rect.w / 2).toBeCloseTo(frame.x + frame.w / 2);
        expect(rect.y + rect.h / 2).toBeCloseTo(frame.y + frame.h / 2);
      } else {
        // By its centre: the weight that the group reads is drawn smaller.
        const was = before.drawn.get(key)!;
        expect(rect.x + rect.w / 2).toBeCloseTo(was.x + was.w / 2);
        expect(rect.y + rect.h / 2).toBeCloseTo(was.y + was.h / 2);
      }
    }
  });

  it("moves a card that grows clear of the others, and of a frame it is not in", () => {
    const at = (id: string, x: number, w: number): PlacedGraphNode => ({ id, kind: "tensor", x, y: 0, w, h: 40 });
    const base = [at("A", 0, 200), at("B", 210, 40), at("C", 400, 40)];
    const drawn = new Map<string, Rect>([["t:A", { x: 60, y: 0, w: 40, h: 40 }], ["t:B", { x: 150, y: 0, w: 40, h: 40 }], ["t:C", { x: 400, y: 0, w: 40, h: 40 }]]);
    const still = keptInPlace(drawn, base), rects = (offsets: NodeOffsets) => base.map((node) =>
      ({ x: node.x + (offsets[`t:${node.id}`]?.dx ?? 0), y: node.y + (offsets[`t:${node.id}`]?.dy ?? 0), w: node.w, h: node.h }));
    expect(rectsOverlap(rects(still)[0], rects(still)[1], 0)).toBe(true);
    for (const frames of [[], [{ key: "g", nodes: ["t:B"] }]]) {
      const [a, b, c] = rects(clearOfGrown(drawn, base, still, frames));
      expect(rectsOverlap(a, frames.length ? frameBounds(frameRect([b])!) : b, 0)).toBe(false);
      expect([b, c]).toEqual(rects(still).slice(1));
    }
    // Where nothing is covered, nothing moves.
    expect(clearOfGrown(drawn, base.slice(1), still, [])).toEqual(keptInPlace(drawn, base.slice(1)));
  });

  it("keeps frames clean where folding a group enlarges the cards inside another", () => {
    const graph = compileDSL(`
X = Tensor(256, 256)
H = reshape(X, [256, 32, 8])
R0 = reshape(H, [256, 256])
R1 = relu(R0)
R2 = exp(R1)
S1 = tanh(R0)
S2 = exp(S1)
S3 = add(S2, R2)
Z = relu(X)
W = Parameter(2048, 256)
V = Parameter(256, 2048)
L = linear(Z, W)
M = relu(L)
N = linear(M, V)
Y = add(S3, N)
`).resolved;
    const group = (...ids: string[]) => ({ nodeIds: ids.map((id) => graph.tensors[id].producer!.nodeId) });
    const mlp = group("L", "M", "N"), others = [group("R1", "R2"), group("S1", "S2")];
    const keyed = ({ nodeIds }: { nodeIds: string[] }) => ({ key: nodeIds[0], nodeIds });
    for (const direction of ["LR", "TB"] as const) for (const open of [others.slice(0, 1), others]) {
      const arrangement = { direction, folded: ["H"] }, px = graphScale(planesOf(graph));
      const before = layoutArtifact(graph, px, {}, { ...arrangement, collapsed: [], framed: [...open, mlp].map(keyed) });
      const after = layoutArtifact(graph, px, {}, { ...arrangement, collapsed: [{ ...keyed(mlp), name: "mlp" }], framed: open.map(keyed) });
      expect(after.scale.px).toBeGreaterThan(2 * before.scale.px);
      const { scene, drawn } = drawnOf(before);
      const { offsets } = placeGroupEdit({ kind: "fold", ...keyed(mlp) }, graph, drawn,
        new Map(scene.frames.map((frame) => [frame.key, frame.rect])), after)!;
      const nodes = after.nodes.map((node) => {
        const { dx, dy } = offsets[nodeKey(node.kind, node.id)] ?? { dx: 0, dy: 0 };
        return { ...node, x: node.x + dx, y: node.y + dy };
      });
      // Otherwise the scene would draw the nodes in conflict back in the new layout's places, among the kept ones.
      expect(frameConflicts(nodes, after.frames!)).toEqual([]);
      expect(nodes.flatMap((a, i) => nodes.slice(i + 1).filter((b) => rectsOverlap(a, b, 0)).map((b) => `${a.id}/${b.id}`))).toEqual([]);
    }
  });
});

describe("unfolding in place", () => {
  it("opens the frame where the node was, leaves nodes clear of it where they were, and breaks no frame", () => {
    const before = drawnOf(folded());
    const node = before.drawn.get(`n:group:${Q[0]}`)!;
    const after = unfolded();
    const offsets = unfoldedInPlace(before.drawn, after.nodes, after.frames![0], node, after.frames!, "LR");
    const { scene, drawn } = drawnOf(after, offsets);
    const frame = scene.frames[0].rect;
    expect(frame.x + frame.w / 2).toBeCloseTo(node.x + node.w / 2);
    expect(frame.y + frame.h / 2).toBeCloseTo(node.y + node.h / 2);
    expect(frameConflicts(scene.nodes, after.frames!)).toEqual([]);
    // Nodes the frame does not reach did not move.
    const inside = new Set(after.frames![0].nodes);
    const still = [...drawn].filter(([key]) => !inside.has(key) && before.drawn.has(key))
      .filter(([key, rect]) => Math.abs(rect.x - before.drawn.get(key)!.x) < 1e-6);
    expect(still.length).toBeGreaterThan(0);
  });

  it("folding then unfolding in place gives back the frame where it was", () => {
    const first = drawnOf(unfolded());
    const frame = first.scene.frames[0].rect;
    const foldedLayout = folded();
    const foldOffsets = foldedInPlace(first.drawn, foldedLayout.nodes, `n:group:${Q[0]}`, frame);
    const mid = drawnOf(foldedLayout, foldOffsets);
    const after = unfolded();
    const offsets = unfoldedInPlace(mid.drawn, after.nodes, after.frames![0], mid.drawn.get(`n:group:${Q[0]}`)!, after.frames!, "LR");
    const again = drawnOf(after, offsets).scene.frames[0].rect;
    expect(again.x).toBeCloseTo(frame.x);
    expect(again.y).toBeCloseTo(frame.y);
  });
});

describe("making room", () => {
  const unit = (key: string, x: number, y = 0, w = 40, h = 20) => ({ keys: [key], rect: { x, y, w, h } });
  it("moves what the block meets away from it, each side its own way, just far enough", () => {
    const moved = makeRoom([unit("before", 0), unit("after", 150), unit("far", 400)], { x: 30, y: 0, w: 120, h: 20 }, "LR");
    expect(moved[0]).toBe(30 - NODE_GAP - 40 - 0);
    expect(moved[1]).toBe(150 + NODE_GAP - 150);
    expect(moved[2]).toBe(0);
  });

  it("passes a push on to what the moved unit then meets", () => {
    const moved = makeRoom([unit("a", 100), unit("b", 150)], { x: 0, y: 0, w: 120, h: 20 }, "LR");
    expect(moved[0]).toBeGreaterThan(0);
    expect(moved[1]).toBeGreaterThan(0);
    expect(150 + moved[1]).toBeGreaterThanOrEqual(100 + moved[0] + 40 + NODE_GAP);
  });

  it("works down the page for a top-to-bottom layout", () => {
    const moved = makeRoom([unit("a", 0, 30)], { x: 0, y: 0, w: 40, h: 40 }, "TB");
    expect(moved[0]).toBe(40 + NODE_GAP - 30);
  });
});

describe("grouping and ungrouping in place", () => {
  const plain = () => layoutArtifact(attention, 1, {}, { direction: "LR", folded: [], collapsed: [] });

  it("draws the frame around the members where they are when nothing else lies inside", () => {
    const before = drawnOf(plain());
    const after = unfolded();
    const offsets = createdInPlace(before.drawn, after.nodes, after.frames![0], after.frames!, "LR");
    const { scene, drawn } = drawnOf(after, offsets);
    expect(frameConflicts(scene.nodes, after.frames!)).toEqual([]);
    for (const [key, rect] of drawn) {
      expect(rect.x).toBeCloseTo(before.drawn.get(key)!.x);
      expect(rect.y).toBeCloseTo(before.drawn.get(key)!.y);
    }
  });

  it("gathers the members and makes room when another node lies among them", () => {
    const before = drawnOf(plain());
    // Kp's card moved into the middle of the Q projection.
    const qp = before.drawn.get("t:Qp")!, kp = before.drawn.get("t:Kp")!;
    const moved = new Map(before.drawn);
    moved.set("t:Kp", { ...kp, x: qp.x, y: qp.y + qp.h + 2 });
    const after = unfolded();
    const offsets = createdInPlace(moved, after.nodes, after.frames![0], after.frames!, "LR");
    expect(frameConflicts(drawnOf(after, offsets).scene.nodes, after.frames!)).toEqual([]);
  });

  it("keeps every node where it was drawn", () => {
    const before = drawnOf(unfolded());
    const after = plain();
    const { drawn } = drawnOf(after, keptInPlace(before.drawn, after.nodes));
    for (const [key, rect] of drawn) expect(rect.x).toBeCloseTo(before.drawn.get(key)!.x);
  });
});


describe("placing a group edit", () => {
  const before = (layout: BaseGraphLayout) => {
    const { scene, drawn } = drawnOf(layout);
    return { drawn, frames: new Map(scene.frames.map((frame) => [frame.key, frame.rect])) };
  };

  it("folds onto the frame drawn before, the frame shrinking onto the group's node", () => {
    const was = before(unfolded());
    const placed = placeGroupEdit({ kind: "fold", key: Q[0], nodeIds: Q }, attention, was.drawn, was.frames, folded())!;
    expect(placed.motion.ghost).toEqual({ from: was.frames.get(Q[0]), to: `n:group:${Q[0]}` });
    expect(placed.offsets).toEqual(foldedInPlace(was.drawn, folded().nodes, `n:group:${Q[0]}`, was.frames.get(Q[0])!));
  });

  it("unfolds out of the group's node drawn before", () => {
    const was = before(folded());
    const after = unfolded();
    const placed = placeGroupEdit({ kind: "unfold", key: Q[0], nodeIds: Q }, attention, was.drawn, was.frames, after)!;
    expect(placed.motion.appearFrom).toEqual(was.drawn.get(`n:group:${Q[0]}`));
    const { drawn } = drawnOf(after, placed.offsets);
    const anchor = was.drawn.get(`n:group:${Q[0]}`)!;
    const frame = buildGraphScene(after, placed.offsets).frames[0].rect;
    expect(frame.x + frame.w / 2).toBeCloseTo(anchor.x + anchor.w / 2);
    expect(drawn.get("t:X")).toBeDefined();
  });

  it("ungroups an unfolded group with nothing moving, and a folded one as unfolding would place it", () => {
    const plain = layoutArtifact(attention, 1, {}, { direction: "LR", folded: [], collapsed: [] });
    const open = before(unfolded());
    const kept = placeGroupEdit({ kind: "ungroup", key: Q[0], nodeIds: Q }, attention, open.drawn, open.frames, plain)!;
    expect(kept.offsets).toEqual(keptInPlace(open.drawn, plain.nodes));
    expect(kept.motion.appearFrom).toBeNull();

    const shut = before(folded());
    const opened = placeGroupEdit({ kind: "ungroup", key: Q[0], nodeIds: Q }, attention, shut.drawn, shut.frames, plain)!;
    expect(opened.motion.appearFrom).toEqual(shut.drawn.get(`n:group:${Q[0]}`));
    expect(groupMemberKeys(attention, plain.nodes, Q).sort())
      .toEqual(["n:einsum_Qp", "n:permute_dims_Qh", "n:reshape_Q4", "t:Q4", "t:Qp"]);
  });

  it("gives up when the picture before lacks what the edit refers to", () => {
    const shut = before(folded());
    expect(placeGroupEdit({ kind: "fold", key: Q[0], nodeIds: Q }, attention, shut.drawn, shut.frames, folded())).toBeNull();
    expect(placeGroupEdit({ kind: "unfold", key: Q[0], nodeIds: Q }, attention, new Map(), new Map(), unfolded())).toBeNull();
  });
});
