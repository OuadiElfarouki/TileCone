import { describe, expect, it } from "vitest";
import { EXAMPLES } from "../../../src/examples/index";
import { compileDSL } from "../../../src/parse/compiler";
import { foldedInPlace } from "../../../src/view/graph/disclosure-placement";
import { RANK_GAP, rectsOverlap } from "../../../src/view/graph/graph-geometry";
import { buildGraphScene, nodeKey, type BaseGraphLayout, type GraphScene } from "../../../src/view/graph/graph-scene";
import { keptMoves, subtractOffsets, type NodeOffsets } from "../../../src/view/graph/node-layout";
import { closedBands, tidiedOffsets } from "../../../src/view/graph/tidy";
import { operationGroupSelection } from "../../../src/view/operation-groups";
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

  it("has nothing to close in a generated layout with framed groups either", () => {
    const { topo } = attention;
    for (const direction of ["LR", "TB"] as const)
      for (let first = 0; first + 3 <= topo.length; first++) {
        const nodeIds = topo.slice(first, first + 3).map((node) => node.id);
        if (operationGroupSelection(attention, [], nodeIds).reason) continue;
        const layout = layoutArtifact(attention, 1, {}, { direction, folded: [], collapsed: [], framed: [{ key: nodeIds[0], nodeIds }] });
        expect(tidy(layout, buildGraphScene(layout, {})), `${direction} ${nodeIds[0]}`).toBeNull();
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

  /* Which side of a band comes back is not seen, as the view is fitted again. It
     shows later, when folding keeps only what is left of the reader's own moves. */
  describe("and what the reader moved", () => {
    const chain = compileDSL("X = Tensor(16, 32)\nA = relu(X)\nB = abs(A)\nC = exp(B)\nD = relu(C)\n").resolved;
    for (const direction of ["LR", "TB"] as const) {
      const layout = layoutArtifact(chain, 1, {}, { direction, folded: [], collapsed: [], framed: [] });
      const by = (along: number, aside = 0) => direction === "LR" ? { dx: along, dy: aside } : { dx: aside, dy: along };
      const tidyFrom = (offsets: NodeOffsets, placement: NodeOffsets = {}) => {
        const scene = buildGraphScene(layout, offsets);
        const after = tidiedOffsets(layout.nodes, scene.nodes, scene.frames, direction, offsets, placement)!;
        return { after, own: keptMoves(subtractOffsets(offsets, placement), offsets, after) };
      };
      const largest = (offsets: NodeOffsets) =>
        Math.max(0, ...Object.values(offsets).map((move) => Math.abs(direction === "LR" ? move.dx : move.dy)));

      it.each([
        ["the first node back", { "t:X": by(-500) }],
        ["the last node on", { "t:D": by(500) }],
        ["both ends out", { "t:X": by(-500), "t:D": by(700) }],
        ["the two halves apart, neither staying", {
          "t:X": by(-200), "n:elementwise_A": by(-200), "t:A": by(-200), "n:elementwise_B": by(-200), "t:B": by(-200),
          "n:elementwise_C": by(300), "t:C": by(300), "n:elementwise_D": by(300), "t:D": by(300),
        }],
        ["the first two apart, both back", { "t:X": by(-900), "n:elementwise_A": by(-400) }],
      ] as [string, NodeOffsets][])(`leaves nothing of a move that took %s (${direction})`, (_, offsets) => {
        const { after, own } = tidyFrom(offsets);
        expect(largest(own)).toBeLessThan(1);
        expect(largest(after)).toBeLessThan(1);
      });

      it.each([
        ["on, beside room a placement left", { "t:X": by(15) }, { "n:elementwise_D": by(300), "t:D": by(300) }],
        ["on, beside a gap another move made", { "t:X": by(15), "t:D": by(500) }, {}],
        ["back, away from a gap another move made", { "t:X": by(-15), "n:elementwise_A": by(-15), "t:D": by(500) }, {}],
      ] as [string, NodeOffsets, NodeOffsets][])(`keeps a move of the first node %s (${direction})`, (_, moves, held) => {
        const { own } = tidyFrom({ ...held, ...moves }, held);
        expect(own["t:X"]).toEqual(moves["t:X"]);
        expect(own["t:D"]).toBeUndefined();
      });

      it(`takes back a move to the left beside room a placement left (${direction})`, () => {
        const held = { "n:elementwise_D": by(300), "t:D": by(300) };
        const { own } = tidyFrom({ ...held, "t:X": by(-500, 40) }, held);
        expect(largest(own)).toBeLessThan(1);
        expect(own["t:X"]).toEqual(by(0, 40));
      });
    }

    it("keeps the offset of a card that is folded away", () => {
      const layout = layoutArtifact(chain, 1, {}, { direction: "LR", folded: [], collapsed: [], framed: [] });
      const base = layout.nodes.filter((node) => node.id !== "B");
      const offsets = { "t:B": { dx: 25, dy: 5 }, "t:D": { dx: 500, dy: 0 } };
      const nodes = buildGraphScene(layout, offsets).nodes.filter((node) => node.id !== "B");
      const after = tidiedOffsets(base, nodes, [], "LR", offsets)!;
      expect(after["t:B"]).toEqual({ dx: 25, dy: 5 });
      expect(keptMoves(offsets, offsets, after)["t:B"]).toEqual({ dx: 25, dy: 5 });
    });
  });
});
