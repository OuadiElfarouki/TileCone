import { describe, expect, it } from "vitest";
import { resolveGraph, type ResolvedGraph } from "../../../src/core/graph";
import { buildBaseGraphLayout, type TensorMeasure } from "../../../src/view/graph/base-layout";
import { buildGraphScene, sameDrawing, type Arrangement, type BaseGraphLayout } from "../../../src/view/graph/graph-scene";
import { WORLD_MARGIN } from "../../../src/view/graph/graph-geometry";
import { G } from "../../corpus/harness";

const measure = () => ({ w: 100, h: 60 });
/** A layout of cards whose size depends on nothing else drawn. */
const layoutOf = (graph: ResolvedGraph, size: TensorMeasure, arrangement?: Arrangement): BaseGraphLayout =>
  ({ ...buildBaseGraphLayout(graph, () => size, arrangement), scale: { px: 1, small: {} } });

describe("structural graph layout", () => {
  it("preserves repeated operand links that Dagre collapses for placement", () => {
    const resolved = resolveGraph(
      G({ X: [4, 4] }, [["mul", "matmul", ["X", "X"], ["Y"]]])
    );
    const layout = layoutOf(resolved, measure);

    expect(layout.links.filter((link) => link.from === "t:X" && link.to === "n:mul"))
      .toHaveLength(2);
    expect(
      layout.links
        .filter((link) => link.from === "t:X" && link.to === "n:mul")
        .map((link) => link.operandSlot)
    ).toEqual([0, 1]);
    expect(layout.links).toHaveLength(3);
    expect(layout.nodes).toHaveLength(3);
  });

  it("labels only inputs of multi-operand operations", () => {
    const resolved = resolveGraph(
      G(
        { A: [4, 4], B: [4, 4] },
        [
          ["mul", "matmul", ["A", "B"], ["Y"]],
          ["copy", "identity", ["Y"], ["Z"]],
        ]
      )
    );
    const layout = layoutOf(resolved, measure);

    expect(
      layout.links
        .filter((link) => link.to === "n:mul")
        .map((link) => link.operandSlot)
    ).toEqual([0, 1]);
    expect(layout.links.find((link) => link.to === "n:copy")?.operandSlot).toBeUndefined();
    expect(layout.links.find((link) => link.from === "n:mul")?.operandSlot).toBeUndefined();
  });

  it.each([[[null, 0.5, null], [0, 2]], [[1, null, null], [1, 2]], [[null, null, 3], [0, 1]]])(
    "labels operands by their position in the call, with numbers %j", (numbers, positions) => {
      const resolved = resolveGraph(G({ A: [4], B: [4] }, [["n", "elementwise", ["A", "B"], ["Y"], { fn: "add", numbers }]]));
      const layout = layoutOf(resolved, measure);
      expect(layout.links.filter((link) => link.to === "n:n").map((link) => link.operandSlot)).toEqual(positions);
      expect(buildGraphScene(layout, {}).edges.flatMap((e) => e.operandLabel?.text ?? [])).toEqual(positions.map((p) => `arg${p}`));
    });

  it("uses the supplied tensor measurement policy verbatim", () => {
    const resolved = resolveGraph(G({ X: [4] }, []));
    const layout = layoutOf(resolved, () => ({ w: 173, h: 91 }));
    const tensor = layout.nodes.find((node) => node.id === "X")!;

    expect({ w: tensor.w, h: tensor.h }).toEqual({ w: 173, h: 91 });
  });
});

describe("live graph scene projection", () => {
  const base: BaseGraphLayout = {
    direction: "LR", folded: [], collapsed: [], scale: { px: 1, small: {} },
    nodes: [
      { id: "X", kind: "tensor", x: 20, y: 30, w: 100, h: 60 },
      { id: "op", kind: "op", x: 200, y: 45, w: 64, h: 30 },
    ],
    links: [{ from: "t:X", to: "n:op", tensorId: "X", opId: "op" }],
    width: 284,
    height: 110,
  };

  it("resizes one card and reroutes without moving its peers or changing base placement", () => {
    const normal = buildGraphScene(base, {});
    const resized = buildGraphScene(base, {}, { "t:X": { w: 150, h: 90 } });
    expect(resized.nodes[0]).toMatchObject({ x: 20, y: 30, w: 150, h: 90 });
    expect(resized.nodes[1]).toEqual(normal.nodes[1]);
    expect(resized.edges[0].path).not.toBe(normal.edges[0].path);
    expect(base.nodes[0].w).toBe(100);
  });

  it("moves either kind of node and reroutes their connectors", () => {
    const before = buildGraphScene(base, {});
    const after = buildGraphScene(base, {
      "t:X": { dx: 15, dy: 25 },
      "n:op": { dx: -10, dy: 5 },
    });

    expect(after.nodes.find((node) => node.id === "X")).toMatchObject({ x: 35, y: 55 });
    expect(after.nodes.find((node) => node.id === "op")).toMatchObject({ x: 190, y: 50 });
    expect(after.edges[0].path).not.toBe(before.edges[0].path);
    expect(base.nodes[0]).toMatchObject({ x: 20, y: 30 });
    expect(base.nodes[1]).toMatchObject({ x: 200, y: 45 });
  });

  /* The key carries the kind, so a tensor and an operation that share a name
     are still two nodes: moving the card must leave the operator where dagre
     put it. */
  it("keeps the two id spaces apart", () => {
    const shared: BaseGraphLayout = {
      ...base,
      nodes: [
        { id: "mul", kind: "tensor", x: 20, y: 30, w: 100, h: 60 },
        { id: "mul", kind: "op", x: 200, y: 45, w: 64, h: 30 },
      ],
      links: [{ from: "t:mul", to: "n:mul", tensorId: "mul", opId: "mul" }],
    };
    const scene = buildGraphScene(shared, { "t:mul": { dx: 40, dy: 0 } });

    expect(scene.nodes.find((node) => node.kind === "tensor")).toMatchObject({ x: 60 });
    expect(scene.nodes.find((node) => node.kind === "op")).toMatchObject({ x: 200 });
  });

  it("bounds what is drawn and the world margin, not the area that a move leaves empty", () => {
    for (const offset of [{ dx: 0, dy: 0 }, { dx: 300, dy: 200 }, { dx: 10, dy: 5 }]) {
      const { nodes, left, top, width, height } = buildGraphScene(base, { "t:X": offset });
      expect(left).toBe(Math.min(...nodes.map((node) => node.x)) - WORLD_MARGIN);
      expect(top).toBe(Math.min(...nodes.map((node) => node.y)) - WORLD_MARGIN);
      expect(left + width).toBe(Math.max(...nodes.map((node) => node.x + node.w)) + WORLD_MARGIN);
      expect(top + height).toBe(Math.max(...nodes.map((node) => node.y + node.h)) + WORLD_MARGIN);
    }
  });

  it("includes cards moved left or above the original scene origin", () => {
    const scene = buildGraphScene(base, { "t:X": { dx: -150, dy: -100 } });
    const tensor = scene.nodes.find((node) => node.id === "X")!;

    expect(scene.left).toBe(tensor.x - WORLD_MARGIN);
    expect(scene.top).toBe(tensor.y - WORLD_MARGIN);
  });

  it("fans repeated links into independently keyed routes", () => {
    const repeated: BaseGraphLayout = {
      ...base,
      links: [
        { ...base.links[0], operandSlot: 0 },
        { ...base.links[0], operandSlot: 1 },
      ],
    };
    const scene = buildGraphScene(repeated, {});

    expect(scene.edges.map((edge) => edge.key)).toEqual(["t:X|n:op#0", "t:X|n:op#1"]);
    expect(scene.edges.map((edge) => edge.operandLabel?.text)).toEqual(["arg0", "arg1"]);
    expect(scene.edges[0].operandLabel).not.toEqual(scene.edges[1].operandLabel);
    expect(scene.edges[0].path).not.toBe(scene.edges[1].path);
    expect(scene.edges[0].mark).not.toBe(scene.edges[1].mark);
  });
});

/* A card's box is as wide as its header label and as tall as its header rows;
   its connectors end on its grid, the part that stands for the tensor. */
describe("connectors end on a card's grid", () => {
  const vector = { w: 300, h: 240, port: { x: 140, y: 40, w: 20, h: 200 } };
  const connected = () => {
    const resolved = resolveGraph(G({ X: [8] }, [["copy", "identity", ["X"], ["Y"]]]));
    return layoutOf(resolved, (tensor) => (tensor.id === "X" ? vector : measure()));
  };
  const start = (path: string) => path.match(/^M\s*([-\d.]+)[ ,]([-\d.]+)/)!.slice(1).map(Number);

  it("carries the grid's rect through layout", () => {
    expect(connected().nodes.find((node) => node.id === "X")!.port).toEqual(vector.port);
  });

  it("leaves from the grid's side at its middle, not from the box's", () => {
    const scene = buildGraphScene(connected(), {});
    const x = scene.nodes.find((node) => node.id === "X")!;
    const edge = scene.edges.find((e) => e.from === "t:X")!;
    const [sx, sy] = start(edge.path);
    expect(sx).toBeCloseTo(x.x + vector.port.x + vector.port.w, 6);
    expect(sy).toBeCloseTo(x.y + vector.port.y + vector.port.h / 2, 6);
  });

  it("follows a resized card's grid", () => {
    const resized = { w: 300, h: 340, port: { x: 130, y: 40, w: 40, h: 300 } };
    const scene = buildGraphScene(connected(), {}, { "t:X": resized });
    const x = scene.nodes.find((node) => node.id === "X")!;
    const [sx] = start(scene.edges.find((e) => e.from === "t:X")!.path);
    expect(sx).toBeCloseTo(x.x + resized.port.x + resized.port.w, 6);
  });
});

describe("layout direction", () => {
  /** X through `length` unary operations: one long row, or one long column. */
  const chain = (length: number) => resolveGraph(G({ X: [4] },
    Array.from({ length }, (_, i) => [`n${i}`, "identity", [i ? `T${i - 1}` : "X"], [`T${i}`]])));
  const size = (w: number, h: number) => () => ({ w, h });

  it("stays left to right while that is readable", () =>
    expect(layoutOf(chain(2), measure).direction).toBe("LR"));

  it("turns a long row of flat cards downwards", () => {
    const layout = layoutOf(chain(6), size(200, 30));
    expect(layout.direction).toBe("TB");
    expect(layout.height).toBeGreaterThan(layout.width);
  });

  it("does not turn a graph that gains little by it", () =>
    // Square cards make the column nearly as long as the row, on a canvas nearly square.
    expect(layoutOf(chain(6), size(200, 200)).direction).toBe("LR"));

  it("keeps a direction it is given", () => {
    expect(layoutOf(chain(6), size(200, 30), { direction: "LR", folded: [] }).direction).toBe("LR");
    expect(layoutOf(chain(2), measure, { direction: "TB", folded: [] }).direction).toBe("TB");
  });

  it("enters every node from above when laid out downwards, however far to the side", () => {
    const resolved = resolveGraph(G({ A: [4, 4], B: [4, 4], C: [4, 4] },
      [["s", "elementwise", ["A", "B", "C"], ["Y"], { fn: "add" }]]));
    const layout = layoutOf(resolved, size(400, 40), { direction: "TB", folded: [] });
    const { nodes, edges } = buildGraphScene(layout, {});
    const bottom = (id: string) => { const n = nodes.find((node) => node.id === id)!; return n.y + n.h; };
    const op = nodes.find((node) => node.id === "s")!;
    for (const edge of edges.filter((e) => e.to === "n:s")) {
      const ends = edge.path.match(/-?[\d.]+/g)!.map(Number);
      expect(ends[1]).toBeCloseTo(bottom(edge.tensorId), 0);
      expect(ends[7]).toBeCloseTo(op.y, 0);
    }
  });
});

describe("same drawing", () => {
  const group = { key: "a", name: "A", nodeIds: ["a", "b"] };
  const drawn = (collapsed: typeof group[]) => ({ direction: "LR" as const, folded: [], collapsed });
  it("keeps a renamed group the same drawing, so placement is carried", () => {
    expect(sameDrawing(drawn([group]), drawn([{ ...group, name: "A longer name" }]))).toBe(true);
  });
  it("tells collapsing and membership apart", () => {
    expect(sameDrawing(drawn([group]), drawn([]))).toBe(false);
    expect(sameDrawing(drawn([group]), drawn([{ ...group, nodeIds: ["a", "b", "c"] }]))).toBe(false);
  });
});
