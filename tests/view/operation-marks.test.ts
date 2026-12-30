import { describe, expect, it } from "vitest";
import { compileDSL } from "../../src/parse/compiler";
import {
  drawnUnits, foldedGroupUnits, liveSeed, marksWithout, NO_MARKS, rangeMarks, rectangleMarks, seededMarks, toggledMarks, unitMark, wholeUnits,
} from "../../src/view/operation-marks";

const graph = compileDSL("X = Tensor(8)\nA = relu(X)\nB = abs(A)\nC = exp(B)\nD = negative(X)\n").resolved;
const ids = (name: string) => graph.topo.find((node) => graph.tensors[node.outputs[0]].name === name)!.id;
const [A, B, C, D] = ["A", "B", "C", "D"].map(ids);

describe("operation marks", () => {
  it("marks with the first Ctrl/Cmd-click after a plain click, the plain-clicked operation too", () => {
    expect(toggledMarks(graph, seededMarks([A]), [B]).ids).toEqual([A, B]);
    expect(toggledMarks(graph, NO_MARKS, [B]).ids).toEqual([B]);
  });

  it("seeds with the whole unit a plain click probed, such as a fold node's operations", () => {
    expect(toggledMarks(graph, seededMarks([A, B]), [D]).ids).toEqual([A, B, D]);
  });

  it("keeps the seed only while the probe is in it", () => {
    const seeded = seededMarks([A, B]);
    expect(liveSeed(seeded, B)).toBe(seeded);
    expect(liveSeed(seeded, null).seed).toBeNull();
    expect(liveSeed(seeded, C).seed).toBeNull();
    expect(toggledMarks(graph, liveSeed(seeded, null), [D]).ids).toEqual([D]);
  });

  it("starts a range from all of a plain-clicked fold node", () => {
    // Shift-click on A after a plain click on the fold node of B and C: C is part of what was clicked.
    expect([...rangeMarks(graph, [], seededMarks([B, C]), [A], false).ids].sort()).toEqual([A, B, C].sort());
  });

  it("drops the anchor a plain click set when its probe is dismissed, and keeps one that marking set", () => {
    expect(liveSeed(seededMarks([A]), null).anchor).toBeNull();
    expect(rangeMarks(graph, [], liveSeed(seededMarks([A]), null), [C], false).ids).toEqual([C]);
    const marked = { ...toggledMarks(graph, NO_MARKS, [B]), seed: [A] };
    expect(liveSeed(marked, null).anchor).toEqual([B]);
  });

  it("reshapes a range from all of a fold node at every Shift-click", () => {
    const once = rangeMarks(graph, [], seededMarks([B, C]), [A], false);
    const twice = rangeMarks(graph, [], once, [D], false);
    expect(twice.anchor).toEqual([B, C]);
    // D shares no path with B or C, so the range is the fold and D, not one of the fold's operations.
    expect([...twice.ids].sort()).toEqual([B, C, D].sort());
  });

  it("unmarks a unit all marked, and marks all of one partly marked", () => {
    const marked = toggledMarks(graph, NO_MARKS, [A, B]);
    expect(toggledMarks(graph, marked, [A, B]).ids).toEqual([]);
    expect(toggledMarks(graph, toggledMarks(graph, NO_MARKS, [A]), [A, B]).ids).toEqual([A, B]);
  });

  it("does not seed with an operation that is part of the clicked unit", () => {
    expect(toggledMarks(graph, seededMarks([A]), [A]).ids).toEqual([A]);
  });

  it("marks the operations between the anchor and a Shift-click, replacing or adding", () => {
    const anchored = toggledMarks(graph, NO_MARKS, [A]);
    expect(rangeMarks(graph, [], anchored, [C], false).ids).toEqual([A, B, C]);
    const withD = toggledMarks(graph, NO_MARKS, [D]);
    expect(rangeMarks(graph, [], { ...withD, anchor: [A] }, [C], true).ids).toEqual([D, A, B, C]);
  });

  it("widens a range or rectangle to whole folded groups", () => {
    const folded = [{ name: "G", nodeIds: [B, C], collapsed: true }];
    expect(wholeUnits([A, B], foldedGroupUnits(folded))).toEqual([A, B, C]);
    expect(rectangleMarks(foldedGroupUnits(folded), NO_MARKS, [C], false).ids).toEqual([C, B]);
    expect(foldedGroupUnits([{ ...folded[0], collapsed: false }])).toEqual([]);
  });

  it("widens a range on the canvas to whole fold nodes, which can hold an operation off the path", () => {
    const attention = compileDSL("Q = Tensor(8, 16)\nK = Tensor(8, 16)\nq = relu(Q)\nk = relu(K)\nkt = permute_dims(k, [1, 0])\nS = matmul(q, kt)\nP = softmax(S, axis=1)\n").resolved;
    const op = (name: string) => attention.topo.find((node) => attention.tensors[node.outputs[0]].name === name)!.id;
    const kt = attention.nodes.find((node) => node.id === op("kt"))!.outputs[0];
    const start = seededMarks([op("q")]);
    expect(rangeMarks(attention, drawnUnits(attention, [], [kt]), start, [op("P")], false).ids.slice().sort())
      .toEqual(["q", "kt", "S", "P"].map(op).sort());
    // With every node drawn, the transpose is a node of its own and off the path.
    expect(rangeMarks(attention, drawnUnits(attention, [], []), start, [op("P")], false).ids).not.toContain(op("kt"));
  });

  it("drops what a fold hides, the anchor and seed included", () => {
    const marks = { ids: [A, B], anchor: [B], seed: [B] };
    expect(marksWithout(marks, [B])).toEqual({ ids: [A], anchor: null, seed: null });
  });

  it("tells a node whether all, some or none of its operations are marked", () => {
    const marks = { ids: [A], anchor: [A], seed: null };
    expect(unitMark(marks, [A])).toBe("all");
    expect(unitMark(marks, [A, B])).toBe("some");
    expect(unitMark(marks, [C])).toBe("none");
  });
});
