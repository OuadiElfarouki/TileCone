import { describe, expect, it } from "vitest";
import { EXAMPLES } from "../../../src/examples/index";
import { compileDSL } from "../../../src/parse/compiler";
import { markedSetKeys, markPreview, nodeUnit, operationsTouched, unitInTheWay } from "../../../src/view/graph/marking";
import type { PlacedGraphNode } from "../../../src/view/graph/graph-scene";

const attention = compileDSL(EXAMPLES.find((example) => example.name === "Multi-head attention")!.dsl).resolved;
const Q = ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"];
const group = (collapsed: boolean) => ({ name: "Q projection", nodeIds: Q, collapsed });

describe("what a canvas node stands for", () => {
  it("is the operation itself, a fold node's calls, or a folded group's members", () => {
    expect(nodeUnit({ id: "einsum_Qp" }, [])).toEqual(["einsum_Qp"]);
    expect(nodeUnit({ id: "reshape_Q4", calls: ["einsum_Qp", "reshape_Q4"] }, [])).toEqual(["einsum_Qp", "reshape_Q4"]);
    expect(nodeUnit({ id: "group:einsum_Qp", group: "einsum_Qp", calls: ["einsum_Qp"] }, [group(true)])).toEqual(Q);
  });
});

describe("what the marks preview", () => {
  it("shows the tensors a group of the marks would fold away", () => {
    const preview = markPreview(attention, [], Q);
    expect([...preview.folds]).toEqual(["Qp", "Q4"]);
    expect(preview.between.size).toBe(0);
  });

  it("shows what Fold on canvas would hide when the marks are one unfolded group", () => {
    expect([...markPreview(attention, [group(false)], Q).folds]).toEqual(["Qp", "Q4"]);
    // A folded group already hides them, and a part of a group cannot be folded.
    expect(markPreview(attention, [group(true)], Q).folds.size).toBe(0);
    expect(markPreview(attention, [group(false)], Q.slice(0, 2)).folds.size).toBe(0);
  });

  it("names the operations in the way when they are why the marks cannot form a group", () => {
    const preview = markPreview(attention, [], ["einsum_Qp", "einsum_Scores"]);
    expect(preview.folds.size).toBe(0);
    expect([...preview.between]).toEqual(["reshape_Q4", "permute_dims_Qh"]);
    expect(unitInTheWay(["reshape_Q4"], preview.between)).toBe(true);
    expect(unitInTheWay(["einsum_Qp"], preview.between)).toBe(false);
  });

  it("previews nothing for no marks or a single one", () => {
    for (const ids of [[], ["einsum_Qp"]]) {
      const preview = markPreview(attention, [], ids);
      expect(preview.folds.size + preview.between.size).toBe(0);
    }
  });
});

const box = (kind: "op" | "tensor", id: string, x: number, extra: Partial<PlacedGraphNode> = {}): PlacedGraphNode =>
  ({ kind, id, x, y: 0, w: 40, h: 20, ...extra });

describe("what a move of the marked set carries", () => {
  it("takes the nodes whose operations are all marked and the tensors the preview would fold", () => {
    const nodes = [
      box("op", "einsum_Qp", 0), box("tensor", "Qp", 50), box("op", "reshape_Q4", 100), box("tensor", "Q4", 150),
      box("op", "permute_dims_Qh", 200), box("tensor", "Qh", 250), box("op", "einsum_Scores", 300),
    ];
    const marks = { ids: Q, anchor: [Q[0]], seed: null };
    expect(markedSetKeys(nodes, [], marks, markPreview(attention, [], Q).folds))
      .toEqual(["n:einsum_Qp", "t:Qp", "n:reshape_Q4", "t:Q4", "n:permute_dims_Qh"]);
  });

  it("leaves out a fold node or folded group only partly marked", () => {
    const nodes = [box("op", "reshape_Q4", 0, { calls: ["einsum_Qp", "reshape_Q4"] }), box("op", "einsum_Scores", 100)];
    const marks = { ids: ["reshape_Q4", "einsum_Scores"], anchor: null, seed: null };
    expect(markedSetKeys(nodes, [], marks, new Set())).toEqual(["n:einsum_Scores"]);
  });
});

describe("what a marking rectangle takes in", () => {
  it("is every operation the touched nodes stand for, a folded group's included", () => {
    const nodes = [
      box("op", "group:einsum_Qp", 0, { group: "einsum_Qp", calls: Q }), box("tensor", "Qh", 60), box("op", "einsum_Scores", 200),
    ];
    expect(operationsTouched(nodes, [group(true)], { x: -5, y: -5, w: 120, h: 30 })).toEqual(Q);
    expect(operationsTouched(nodes, [group(true)], { x: 55, y: -5, w: 40, h: 30 })).toEqual([]);
  });
});
