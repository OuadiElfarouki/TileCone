import { describe, expect, it } from "vitest";
import { EXAMPLES } from "../../../src/examples/index";
import { compileDSL } from "../../../src/parse/compiler";
import { foldTargets } from "../../../src/view/graph/folds";
import type { DrawnArrangement } from "../../../src/view/graph/graph-scene";
import { moduleGroups } from "../../../src/view/operation-groups";
import { canvasSize, scaleRatioLabel } from "../../../src/view/tensor/card-size";
import { arrangedScale, cardPxIn, drawingScale, SMALL_WEIGHT_PX } from "../../../src/view/tensor/drawing-scale";
import { planesOf } from "../../../src/view/tensor/seeds";
import { graphScale } from "../../../src/view/tensor/tiling";
import { layoutArtifact } from "../../../src/worker/layout-jobs";

/** Two linear layers in a group `mlp`, a hidden tensor with a short axis, and a weight read outside too. */
const { resolved } = compileDSL(`
X = Tensor(64, 512)
A = Parameter(2048, 512)
B = Parameter(512, 2048)
S = Parameter(512, 512)
H = linear(X, A)
R = reshape(H, [64, 256, 8])
V = reshape(R, [64, 2048])
T = permute_dims(B, [1, 0])
Q = matmul(V, T)
P = matmul(Q, S)
Y = matmul(P, S)
`);
const graphPx = graphScale(planesOf(resolved));
const [mlp] = moduleGroups(resolved, [{ name: "mlp", operations: ["H", "R", "V", "T", "Q"] }], true);
const folded = drawingScale(resolved, graphPx, [], [mlp]);
const size = (id: string) => canvasSize(resolved.tensors[id].resolved, undefined, cardPxIn(folded, id));

describe("the scale of a drawing", () => {
  it("is the graph's own while nothing is hidden", () => {
    expect(drawingScale(resolved, graphPx, [], [])).toEqual({ px: graphPx, small: {} });
  });

  it("follows the cards that are drawn", () => {
    // The axis of 8, on a hidden tensor, sets the scale of the whole graph.
    expect(graphPx).toBe(14 / 8);
    expect(folded.px).toBe(graphScale([{ rows: 64, cols: 512 }, { rows: 512, cols: 512 }]));
    expect(size("X").w).toBe(size("S").w);
  });

  it("draws small only a weight that folded groups alone read, in proportion", () => {
    expect(Object.keys(folded.small)).toEqual(["A", "B"]);
    expect(size("A").h).toBe(SMALL_WEIGHT_PX);
    expect(size("A").w).toBe(Math.round(SMALL_WEIGHT_PX / 4));
    // The scale of the others is what its card is compared with.
    expect(scaleRatioLabel([2048, 512], undefined, cardPxIn(folded, "A"), folded.px)).toMatch(/^÷\d/);
    // Unfolded, it is drawn to the common scale again.
    expect(arrangedScale({ resolved, graphPx, arrangement: null, operationGroups: [{ ...mlp, collapsed: false }] }).small).toEqual({});
  });

  it("never exceeds the scale of the whole graph", () => {
    for (const { dsl } of EXAMPLES) {
      const graph = compileDSL(dsl).resolved, px = graphScale(planesOf(graph));
      const scale = drawingScale(graph, px, [...foldTargets(graph).keys()], []);
      expect(scale.px).toBeLessThanOrEqual(px);
      expect(scale.small).toEqual({});
    }
  });

  it("is noted on the layout, whose cards have its sizes", () => {
    const collapsed = [{ key: mlp.nodeIds[0], name: "mlp", nodeIds: mlp.nodeIds }];
    const layout = layoutArtifact(resolved, graphPx, {}, { direction: "TB", folded: [], collapsed });
    expect(layout.scale).toEqual(folded);
    const card = layout.nodes.find((node) => node.id === "A")!;
    expect(card.port).toMatchObject(size("A"));
  });

  it("stays as asked when a folded tensor is drawn for as long as it is needed", () => {
    const all = [...foldTargets(resolved).keys()], scale = drawingScale(resolved, graphPx, all, []);
    expect(all).toContain("R");
    const shown: DrawnArrangement = { direction: "TB", folded: all.filter((id) => id !== "R"), collapsed: [], scale };
    const layout = layoutArtifact(resolved, graphPx, {}, shown);
    expect(layout.nodes.some((node) => node.id === "R")).toBe(true);
    expect(layout.scale).toEqual(scale);
  });

  it("sizes a tensor named like a property of every object", () => {
    for (const name of ["toString", "constructor", "valueOf", "__proto__"]) {
      const graph = compileDSL(`${name} = Tensor(8, 16)\nW = Parameter(16, 16)\nY = linear(${name}, W)\nZ = relu(Y)\n`).resolved;
      const px = graphScale(planesOf(graph)), nodeIds = ["Y", "Z"].map((id) => graph.tensors[id].producer!.nodeId);
      for (const collapsed of [[], [{ key: nodeIds[0], name: "g", nodeIds }]]) {
        const layout = layoutArtifact(graph, px, {}, { direction: "LR", folded: [], collapsed });
        expect(cardPxIn(layout.scale, name), name).toBe(layout.scale.px);
        expect(layout.nodes.every((node) => Number.isFinite(node.w + node.h + node.x + node.y)), name).toBe(true);
      }
    }
  });
});
