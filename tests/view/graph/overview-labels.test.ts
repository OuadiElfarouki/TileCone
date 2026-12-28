import { describe, expect, it } from "vitest";
import {
  coversAxesLine,
  LABEL_FLOOR_SCALE,
  operandLabelsLegible,
  overviewLabels,
  overviewTextScale,
} from "../../../src/view/graph/overview-labels";
import type { PlacedGraphNode } from "../../../src/view/graph/graph-scene";

const card = (id: string, x: number, y: number, w = 300): PlacedGraphNode =>
  ({ id, x, y, w, h: 200, kind: "tensor" });

describe("overview names", () => {
  it("keeps short names readable and caps long names inside their card width", () => {
    const nodes = [card("A", 0, 0), card("B", 400, 0)];
    const widths = overviewLabels(nodes, 0.3, { A: "A", B: "a_very_long_tensor_name" }).tensors;
    expect(widths.get("A")! * 0.3).toBeGreaterThanOrEqual(12);
    expect(widths.get("B")! * 0.3).toBeLessThanOrEqual(90);
    expect(overviewLabels(nodes, 1, { A: "A" }).tensors.size).toBe(0);
  });

  it("does not enlarge a name into a neighbouring tensor or operation", () => {
    for (const kind of ["tensor", "op"] as const) {
      const nodes = [card("A", 0, 205), { ...card("B", 0, 0), kind }];
      expect(overviewLabels(nodes, 0.1, { A: "A", B: "B" }).tensors.has("A")).toBe(false);
    }
  });

  it("leaves names small when the whole card is narrower than a readable label", () => {
    const nodes = [card("A", 0, 0), card("B", 300, 0)];
    const widths = overviewLabels(nodes, 0.03, { A: "long_name", B: "long_name" }).tensors;
    // Neither 9px-wide card can support a readable label.
    expect(widths.size).toBe(0);
  });
});

describe("overview operation labels", () => {
  const op = (id: string, x: number, y: number): PlacedGraphNode =>
    ({ id, x, y, w: 70, h: 30, kind: "op" });

  /* The point of placing these separately from tensor names: a node box is
     sized for its label at scale 1, so a counter-scaled label cannot fit it. */
  it("lets an operation label extend past the node box it names", () => {
    const placed = overviewLabels([op("n", 0, 0)], 0.2, { n: "matmul" }).ops.get("n");
    expect(placed).toBeDefined();
    expect(placed!.w).toBeGreaterThan(70);
    // Centred across the node, so it still reads as belonging to it.
    expect(placed!.dy).toBeLessThan(30);
    expect(placed!.dy + 12 / 0.2).toBeGreaterThan(0);
  });

  it("falls back to the gap above the node when a neighbour blocks the middle", () => {
    const nodes = [op("n", 0, 0), card("T", 0, 20, 200)];
    const placed = overviewLabels(nodes, 0.5, { n: "add", T: "T" }).ops.get("n");
    expect(placed).toBeDefined();
    // Above the node's own top edge rather than across its middle.
    expect(placed!.dy).toBeLessThan(0);
  });

  it("drops the label rather than covering a neighbour", () => {
    // Cards on both sides and above and below leave nothing free at this scale.
    const nodes = [
      op("n", 0, 0),
      card("L", -260, -100, 250), card("R", 90, -100, 250),
      card("U", -100, -220, 250), card("D", -100, 40, 250),
    ];
    expect(overviewLabels(nodes, 0.2, {
      n: "einsum", L: "L", R: "R", U: "U", D: "D",
    }).ops.has("n")).toBe(false);
  });
});

/* Counter-scaling keeps a label readable while zooming out, but only down to a
   floor: past it the label shrinks with the graph, so it never grows without
   bound against the nodes it names, and it is dropped once it would be a smudge. */
describe("bounded label growth", () => {
  it("counter-scales down to the floor and no further", () => {
    expect(overviewTextScale(0.5)).toBe(0.5);
    expect(overviewTextScale(LABEL_FLOOR_SCALE / 2)).toBe(LABEL_FLOOR_SCALE);
  });

  it("keeps a name's world size below the floor instead of growing it", () => {
    const nodes = [card("A", 0, 0, 3000)];
    const atFloor = overviewLabels(nodes, LABEL_FLOOR_SCALE, { A: "Scores" }).tensors.get("A")!;
    const below = overviewLabels(nodes, LABEL_FLOOR_SCALE * 0.6, { A: "Scores" }).tensors.get("A")!;
    expect(below).toBeLessThan(atFloor * 1.1);
  });

  it("places no label once the text would be too small to read", () => {
    const nodes = [card("A", 0, 0, 3000), { ...card("n", 4000, 0, 70), kind: "op" as const }];
    const labels = overviewLabels(nodes, LABEL_FLOOR_SCALE * 0.4, { A: "A", n: "matmul" });
    expect(labels.tensors.size).toBe(0);
    expect(labels.ops.size).toBe(0);
  });

  it("draws operand labels only while they are legible", () => {
    expect(operandLabelsLegible(1)).toBe(true);
    expect(operandLabelsLegible(0.6)).toBe(true);
    expect(operandLabelsLegible(0.3)).toBe(false);
  });
});

describe("shapes under overview names", () => {
  const withAxes = (id: string, x: number, y: number, port = 48): PlacedGraphNode =>
    ({ ...card(id, x, y, 120), port: { x: 0, y: port, w: 120, h: 100 } });
  const label = (nodes: PlacedGraphNode[], scale: number) =>
    overviewLabels(nodes, scale, { A: "permute_dims_1", B: "B" }, { A: "[2 × 4 × 16 × 16]" });

  it("shows the shape, wider than the card where there is room", () => {
    const { tensors, shapes } = label([withAxes("A", 0, 0)], 0.34);
    expect(shapes.has("A")).toBe(true);
    expect(tensors.get("A")!).toBeGreaterThan(120);
  });

  it("keeps the identifying suffix when only the shape is too wide", () => {
    const { tensors, shapes } = label([withAxes("A", 0, 0), card("B", 220, 0)], 0.34);
    expect(shapes.has("A")).toBe(false);
    expect(tensors.get("A")! * 0.34).toBeGreaterThan(90);
  });

  it("falls back to the name alone beside a neighbour", () => {
    const { tensors, shapes } = label([withAxes("A", 0, 0), card("B", 130, 0)], 0.34);
    expect(shapes.has("A")).toBe(false);
    expect(tensors.has("A")).toBe(true);
  });

  it("covers the hidden axes only once they are too small to read", () => {
    const covers = (scale: number, port?: number) => coversAxesLine(label([withAxes("A", 0, 0, port)], scale).shapes.get("A"));
    expect(covers(0.4)).toBe(true);
    expect(covers(0.6)).toBe(false);
    // A slider row under the line stays reachable at any scale.
    expect(covers(0.4, 68)).toBe(false);
  });

  it("leaves both out at a readable scale", () =>
    expect(label([withAxes("A", 0, 0)], 0.8).shapes.size).toBe(0));
});

it("gives a folded operation its count where its name has no room", () => {
  const nodes: PlacedGraphNode[] = [card("A", 0, 0, 100), { id: "f", kind: "op", x: 146, y: 0, w: 94, h: 30 }, card("B", 286, 0)];
  const wall = nodes.map((node) => node.kind === "tensor" ? { ...node, y: -300, h: 600 } : node);
  const label = overviewLabels(wall, 0.23, { f: "einsum +2" }, {}, { f: "+2" }).ops.get("f");
  expect(label?.short).toBe(true);
  expect(overviewLabels(wall, 0.23, { f: "einsum" }).ops.has("f")).toBe(false);
});
