import { describe, expect, it } from "vitest";
import { compileDSL } from "../../src/parse/compiler";
import { moduleGroups } from "../../src/view/operation-groups";

const SOURCE = `
X = Tensor(4, 8)
W = Parameter(8, 8)
b = Parameter(8)
P = matmul(X, W)
A = add(P, b)
R = relu(A)
S = exp(R)
T = sigmoid(R)
Y = add(S, T)
`;
const { resolved } = compileDSL(SOURCE);
const groups = (...parts: [string, string[]][]) =>
  moduleGroups(resolved, parts.map(([name, operations]) => ({ name, operations })), true)
    .map((group) => [group.name, group.nodeIds.map((id) => resolved.nodes.find((node) => node.id === id)!.outputs[0])]);

describe("groups named by a module's parts", () => {
  it("lists the operations that produce the named tensors, in graph order", () => {
    expect(groups(["layer", ["R", "P", "A"]], ["head", ["S", "T", "Y"]]))
      .toEqual([["layer", ["P", "A", "R"]], ["head", ["S", "T", "Y"]]]);
    expect(moduleGroups(resolved, [{ name: "layer", operations: ["A", "R"] }], false)[0].collapsed).toBe(false);
  });

  it("needs none for a product with its bias, which folding draws as one node", () => {
    expect(groups(["linear", ["P", "A"]], ["layer", ["P", "A", "R"]])).toEqual([["layer", ["P", "A", "R"]]]);
  });

  it("keeps only names that a saved workspace may hold", () => {
    expect(groups(["  ", ["P", "A", "R"]], [" head ", ["S", "T", "Y"]])).toEqual([["head", ["S", "T", "Y"]]]);
  });

  it("leaves out parts that cannot be one node", () => {
    // Independent results, an operation outside in between, and a tensor nothing produces.
    expect(groups(["apart", ["S", "T"]], ["around", ["A", "S"]], ["input", ["X", "P", "A", "R"]], ["head", ["S", "T", "Y"]]))
      .toEqual([["head", ["S", "T", "Y"]]]);
  });
});
