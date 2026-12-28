import { describe, expect, it } from "vitest";
import { EXAMPLES } from "../../../src/examples/index";
import { compileDSL } from "../../../src/parse/compiler";
import { markPreview, nodeUnit, unitInTheWay } from "../../../src/view/graph/marking";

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
