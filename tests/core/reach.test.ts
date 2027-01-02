import { describe, expect, it } from "vitest";
import { resolveGraph } from "../../src/core/graph";
import { coneReadout } from "../../src/core/metrics";
import { propagateBackward, propagateForward } from "../../src/core/propagate";
import { coneReach } from "../../src/core/reach";
import { box, fromBox } from "../../src/core/region";
import { G } from "../corpus/harness";

const back = (inputs: Record<string, number[]>, nodes: Parameters<typeof G>[1], id: string, b: ReturnType<typeof box>) => {
  const g = resolveGraph(G(inputs, nodes));
  return { g, prop: propagateBackward(g, { tensorId: id, region: fromBox(b) }) };
};

describe("reach of a cone row", () => {
  it("is one operation for each GEMM operand", () => {
    const { prop } = back({ A: [8, 16], B: [16, 8] }, [["mm", "matmul", ["A", "B"], ["C"]]], "C", box([0, 4], [0, 4]));
    const reach = coneReach(prop);
    for (const id of ["A", "B"])
      expect(reach.get(id)).toEqual({ ops: [1, 1], computing: [1, 1], paths: 1n, exact: true });
    expect(reach.get("C")).toEqual({ ops: [0, 0], computing: [0, 0], paths: 1n, exact: true });
  });

  it("states both paths of a residual, where the shortest alone reads as one operation", () => {
    const { prop } = back(
      { A: [4, 4], B: [4, 4] },
      [
        ["mm", "matmul", ["A", "B"], ["H"]],
        ["res", "elementwise", ["H", "A"], ["Y"], { fn: "add" }],
      ],
      "Y",
      box([0, 2], [0, 2])
    );
    expect(coneReach(prop).get("A")).toEqual({ ops: [1, 2], computing: [1, 2], paths: 2n, exact: true });
    expect(coneReach(prop).get("B")).toEqual({ ops: [2, 2], computing: [2, 2], paths: 1n, exact: true });
  });

  it("counts two operand slots reading one tensor as two paths", () => {
    const { prop } = back({ X: [4, 4] }, [["mm", "matmul", ["X", "X"], ["Y"]]], "Y", box([0, 1], [0, 1]));
    expect(coneReach(prop).get("X")).toEqual({ ops: [1, 1], computing: [1, 1], paths: 2n, exact: true });
  });

  it("counts a permutation as an operation that does not compute", () => {
    const { prop } = back(
      { A: [4, 6], B: [4, 5] },
      [
        ["t", "permute_dims", ["A"], ["At"], { perm: [1, 0] }],
        ["mm", "matmul", ["At", "B"], ["C"]],
      ],
      "C",
      box([0, 2], [0, 2])
    );
    expect(coneReach(prop).get("A")).toEqual({ ops: [2, 2], computing: [1, 1], paths: 1n, exact: true });
  });

  it("links only the operand slots that carry part of the cone", () => {
    const { prop } = back(
      { A: [2, 3], B: [4, 3] },
      [["cat", "concat", ["A", "B"], ["Y"], { axis: 0 }]],
      "Y",
      box([0, 1], [0, 3])
    );
    expect(prop.links.map((l) => [l.from, l.to, l.inSlot])).toEqual([["Y", "A", 0]]);
    expect(prop.tensors.has("B")).toBe(false);
  });

  it("follows each output of a split as its own path", () => {
    const { prop } = back(
      { X: [4, 2] },
      [
        ["sp", "split", ["X"], ["P", "Q"], { axis: 0, sizes: [2, 2] }],
        ["add", "elementwise", ["P", "Q"], ["Y"], { fn: "add" }],
      ],
      "Y",
      box([0, 1], [0, 1])
    );
    expect(coneReach(prop).get("X")).toEqual({ ops: [2, 2], computing: [1, 1], paths: 2n, exact: true });
  });

  it("is counted the same way downstream", () => {
    const g = resolveGraph(
      G({ A: [4, 4], B: [4, 4] }, [
        ["mm", "matmul", ["A", "B"], ["H"]],
        ["res", "elementwise", ["H", "A"], ["Y"], { fn: "add" }],
      ])
    );
    const prop = propagateForward(g, { tensorId: "A", region: fromBox(box([0, 1], [0, 1])) });
    expect(coneReach(prop).get("Y")).toEqual({ ops: [1, 2], computing: [1, 2], paths: 2n, exact: true });
  });

  it("agrees with the row depth, which is the shortest path", () => {
    const { g, prop } = back(
      { A: [4, 4], B: [4, 4] },
      [
        ["mm", "matmul", ["A", "B"], ["H"]],
        ["res", "elementwise", ["H", "A"], ["Y"], { fn: "add" }],
      ],
      "Y",
      box([0, 2], [0, 2])
    );
    for (const row of coneReadout(g, prop)) expect(row.reach.ops[0]).toBe(row.depth);
  });
});
