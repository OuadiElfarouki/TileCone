import { describe, expect, it } from "vitest";
import { EXAMPLES } from "../../../src/examples/index";
import { compileDSL } from "../../../src/parse/compiler";
import { foldedInPlace } from "../../../src/view/graph/disclosure-placement";
import { RANK_GAP, rectsOverlap } from "../../../src/view/graph/graph-geometry";
import { buildGraphScene, nodeKey, type BaseGraphLayout, type GraphScene } from "../../../src/view/graph/graph-scene";
import { closedBands, tidiedOffsets } from "../../../src/view/graph/tidy";
import { layoutArtifact } from "../../../src/worker/layout-jobs";

const attention = compileDSL(EXAMPLES.find((example) => example.name === "Multi-head attention")!.dsl).resolved;
const tidy = (layout: BaseGraphLayout, scene: GraphScene) =>
  tidiedOffsets(layout.nodes, scene.nodes, scene.frames, layout.direction);
const drawnAt = (scene: GraphScene) => new Map(scene.nodes.map((node) => [nodeKey(node.kind, node.id), node]));

describe("tidying a layout", () => {
  it("has nothing to close in any generated layout of the examples", () => {
    for (const example of EXAMPLES) {
      const layout = layoutArtifact(compileDSL(example.dsl).resolved, 1, {});
      expect(tidy(layout, buildGraphScene(layout, {})), example.name).toBeNull();
    }
  });

  for (const direction of ["LR", "TB"] as const) {
    const [at, size, across] = direction === "LR" ? ["x", "w", "y"] as const : ["y", "h", "x"] as const;
    // Everything but the last operation, so folding it empties most of the graph.
    const members = attention.topo.slice(0, -1).map((node) => node.id);
    const framed = layoutArtifact(attention, 1, {}, {
      direction, folded: [], collapsed: [], framed: [{ key: members[0], nodeIds: members }],
    });
    const folded = layoutArtifact(attention, 1, {}, {
      direction, folded: [], collapsed: [{ key: members[0], name: "G", nodeIds: members }],
    });
    const before = buildGraphScene(framed, {});
    const inPlace = buildGraphScene(folded,
      foldedInPlace(drawnAt(before), folded.nodes, `n:group:${members[0]}`, before.frames[0].rect));

    it(`closes the room a group folded in place left, and only along the layout (${direction})`, () => {
      const offsets = tidy(folded, inPlace)!;
      const after = buildGraphScene(folded, offsets), was = drawnAt(inPlace);
      const extent = (scene: GraphScene) => Math.max(...scene.nodes.map((node) => node[at] + node[size])) -
        Math.min(...scene.nodes.map((node) => node[at]));
      expect(extent(after)).toBeLessThan(extent(inPlace) - 50);
      for (const node of after.nodes)
        expect(node[across]).toBeCloseTo(was.get(nodeKey(node.kind, node.id))![across]);
      // Once closed, there is nothing left to close.
      expect(tidy(folded, after)).toBeNull();
    });

    it(`keeps the order of the nodes and brings none closer than the gap between ranks (${direction})`, () => {
      const after = buildGraphScene(folded, tidy(folded, inPlace)!), was = drawnAt(inPlace);
      for (const a of after.nodes) for (const b of after.nodes) {
        if (a === b) continue;
        const [oldA, oldB] = [a, b].map((node) => was.get(nodeKey(node.kind, node.id))!);
        const gap = oldB[at] - oldA[at] - oldA[size];
        if (gap >= 0) expect(b[at] - a[at] - a[size]).toBeGreaterThanOrEqual(Math.min(gap, RANK_GAP[direction]) - 1e-6);
        if (!rectsOverlap(oldA, oldB, 0)) expect(rectsOverlap(a, b, 0)).toBe(false);
      }
    });
  }

  it("moves a frame with everything it holds", () => {
    const key = "einsum_Qp", nodeIds = [key, "reshape_Q4", "permute_dims_Qh"];
    const layout = layoutArtifact(attention, 1, {}, {
      direction: "TB", folded: [], collapsed: [], framed: [{ key, nodeIds }],
    });
    const scene = buildGraphScene(layout, {});
    // Everything from the frame down is far below the rest.
    const from = scene.frames[0].rect.y - 20;
    const spread = buildGraphScene(layout, Object.fromEntries(scene.nodes.filter((node) => node.y >= from)
      .map((node) => [nodeKey(node.kind, node.id), { dx: 0, dy: 500 }])));
    const back = closedBands(spread.nodes, spread.frames, "TB");
    const moves = new Set(spread.frames[0].nodes.map((member) => back.get(member)));
    expect(moves.size).toBe(1);
    expect([...moves][0]).toBeGreaterThan(400);
  });
});
